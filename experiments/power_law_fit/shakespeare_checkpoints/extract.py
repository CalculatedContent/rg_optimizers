"""Extract spectra once per distinct model state, including embedded best states."""
from pathlib import Path
import json,io,zipfile,sys,math,hashlib,csv
import numpy as np
from read_pt import checkpoints
ROOT=Path(__file__).resolve().parent
data={}; metrics={}; fingerprints={}
def measure(arm,seed,step,ppl,test=None):
    key=(arm,int(seed),int(step));ppl=float(ppl)
    if key in metrics:
        assert np.isclose(metrics[key][0],ppl,rtol=2e-6), (key,metrics[key],ppl)
        if not test:test=metrics[key][1]
    metrics[key]=[ppl,test]
def add(arm,seed,step,state,source,kind):
    key=(arm,int(seed),int(step))
    assert key in metrics,key
    assert np.array_equal(state['lm_head.weight'],state['transformer.wte.weight'])
    parts={}
    for name in sorted(state):
        w=state[name]
        if w.ndim!=2 or not name.endswith('weight') or name=='lm_head.weight':continue
        if name.endswith('attn.c_attn.weight'):
            for r,v in zip('QKV',np.split(w,3,axis=0)):parts[name+'.'+r]=v
        else:parts[name]=w
    assert len(parts)==26
    sha=hashlib.sha256(b''.join(w.tobytes() for w in parts.values())).hexdigest()
    if key in data:
        assert data[key]['state_sha256']==sha,(key,kind,source,data[key]['source'])
        if kind=='checkpoint': data[key].update(kind=kind,source=source)
        return
    if sha not in fingerprints:
        vals={}
        for name,w in parts.items():
            assert np.isfinite(w).all()
            sv=np.linalg.svd(w.astype(float),full_matrices=False)[1]
            vals[name]=[max(w.shape),(sv*sv).tolist()]
        fingerprints[sha]=vals
    data[key]=dict(arm=arm,seed=seed,step=step,source=source,kind=kind,state_sha256=sha,spectra=fingerprints[sha])
def read(path):
    src=path.stem
    with zipfile.ZipFile(path) as z:
        if 'manifest.json' in z.namelist() and 'best.npz' in z.namelist():
            c=json.loads(z.read('manifest.json'));arm=c['variant'];seed=c['seed']
            for r in c['rows']:
                measure(arm,seed,r['step'],r['validation']['perplexity'],r['test']['perplexity'])
                b=z.read(r['role']+'.npz');assert hashlib.sha256(b).hexdigest()==r['state_sha256']
                with np.load(io.BytesIO(b),allow_pickle=False) as st:add(arm,seed,r['step'],st,src,r['role'])
        elif src=='16453657998':
            for seed in range(1340,1345):
                prefix=f'seed_{seed}/';c=json.loads(z.read(prefix+'checks.json'))
                for key,step in [('initial',0),('early',2000),('final',20000)]:
                    measure('SGDM',seed,step,math.exp(c[key]['recorded']))
                    with np.load(io.BytesIO(z.read(prefix+key+'.npz')),allow_pickle=False) as st:
                        add('SGDM',seed,step,st,src,'initial' if step==0 else 'checkpoint')
        else:
            n=0
            for name,c in checkpoints(z):
                n+=1;seed=c['identity']['seed'];arm={'sgdm':'SGDM','adamw':'AdamW','native':'AdamW'}[c['identity']['arm']]
                p=c['progress']
                for r in p.get('history',[])+p.get('metrics',[]):
                    measure(arm,seed,r['step'],math.exp(r['validation_loss']),r.get('test_ppl') or (r.get('test') or {}).get('perplexity'))
                add(arm,seed,p['step'],c['model'],src,'checkpoint')
                if p['best_state'] is not None:
                    measure(arm,seed,p['best_step'],math.exp(p['best_loss']))
                    add(arm,seed,p['best_step'],p['best_state'],src,'best')
            assert n>0,path
def finish(out):
    # Both native arms start with identical model parameters under the same frozen seed.
    for seed in range(1340,1345):
        key=('SGDM',seed,0);a=('AdamW',seed,0)
        if key in data and a in metrics and a not in data:
            assert abs(math.log(metrics[key][0]/metrics[a][0]))<1e-7
            data[a]=dict(data[key],arm='AdamW',kind='shared_initial')
    out.mkdir(exist_ok=True,parents=True)
    with (out/'spectra.jsonl').open('w') as f:
        for key,row in sorted(data.items()):
            row['validation_ppl'],row['test_ppl']=metrics[key]
            print(json.dumps(row,allow_nan=False,separators=(',',':')),file=f)
    with (out/'perplexity.csv').open('w') as f:
        w=csv.writer(f);w.writerow(('arm','seed','step','validation_ppl','test_ppl','weights_available'))
        for key,vals in sorted(metrics.items()):w.writerow((*key,*vals,int(key in data)))
    print('Saved',len(data),'states',len(data)*26,'layer spectra across',len(metrics),'evaluations')
if __name__=='__main__':
    for parent in sys.argv[2:]:
        for path in sorted(Path(parent).glob('*.zip')):
            print(path,flush=True);read(path)
    finish(Path(sys.argv[1]))
