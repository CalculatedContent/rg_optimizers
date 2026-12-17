import os,sys,json,math,zipfile,hashlib,re,traceback
from pathlib import Path
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from recover import recover
from read_pt import Reader,checkpoints
import ss_real,ss_ijepa2
out=Path('results')
out.mkdir(exist_ok=True)
rows=[]
def put(group,seed,step,stage,b,role,n,x,source,ppl=None):
    x=np.sort(np.array(x,float))
    assert len(x)<=n and x[0]>=-1e-12*x[-1] and np.isfinite(x).all()
    rows.append(dict(raw_min=x[0],zeros=int(sum(x<=0)),group=group,seed=str(seed),step=step,stage=stage,block=int(b),role=role,n=n,m=len(x),source=source,ppl=ppl,x=x.clip(0).tolist()))
for ds,mod in [('ijepa',ss_real),('ijepa2',ss_ijepa2)]:
    for r,x in mod.iter_cases(ds,'.'):
        if r['family'] in ['Q','K']:
            put('JEPA-'+('1k' if ds=='ijepa' else '22k'),'-',0,'pretrained',r['block'],r['family'],r['n'],x,r['source'])
base=Path(ss_real.__file__).parent/'paper092'
import csv
with np.load(base/'spectra.npz') as z:
    for r in csv.DictReader(open(base/'plan.csv')):
        a=re.fullmatch(r's(\d+)_L(\d+)_([KQ])',r['id'])
        if a:
            s,b,k=a.groups()
            x=z[r['id']]
            assert hashlib.sha256(x.astype('<f8').tobytes()).hexdigest()==r['sha256']
            put('Modern29M',42,int(s),'final' if s=='45500' else 'archive',b,k,int(r['n']),x,r['id'])
mu={"16168360253":"control","16167596696":"hold010","16167278030":"momentum99","16166664296":"hold005","16166663806":"hold020"}
ids=[15341026468,15340607427,15340352755,15339585283,15338921325,15293006031,15292810467,15292805454,15292447492,15290793791,15882697690,15880205108,15879990750,15879725960,15878647869]+list(map(int,mu))
def get(i):
    p=Path(str(i)+'.zip')
    recover((f'actions/artifacts/{i}/zip','application/vnd.github+json',p))
    return p
states={}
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
                    matrices.append((b,role,128,np.linalg.svd(v.astype(float),compute_uv=False)**2))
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
for (g,s,t),(_,step,i,matrices,ppl) in sorted(states.items()):
    for m in matrices:put(g,s,step,t,*m,i,ppl)
for g in sorted(set(r['group'] for r in rows)):
    sub=[r for r in rows if r['group']==g]
    print(g,len(sub))
    with open(out/(g+'.jsonl'),'w') as f:
        for r in sub:print(json.dumps(r,allow_nan=False),file=f)
