import sys, json, hashlib, tempfile, time, gzip
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from ladder.metrics import analyze_matrix
import torch
torch.set_num_threads(1)

def fetch(r,tmp,file,rev):
    for i in range(6):
        try: return Path(hf_hub_download(r['repo'],file,revision=rev,cache_dir=tmp))
        except Exception:
            if i==5: raise
            time.sleep(2**i)

def measure(r,pool,out):
    print(r['size'],r['step'],r['revision'])
    with tempfile.TemporaryDirectory() as tmp:
        path=fetch(r,tmp,'model.safetensors',r['revision'])
        with path.open('rb') as f: r['sha256']=hashlib.file_digest(f,'sha256').hexdigest()
        try:
            r['paloma']=json.loads(fetch(r,tmp,'eval_results/step_%d.json'%r['step'],r['tip']).read_text())['paloma']
        except Exception as e:
            print('No author evaluation:',str(e)[:100])
        tasks=[]
        with safe_open(path,framework='pt',device='cpu') as model:
            width={'tiny':96,'small':384,'medium':768}[r['size']]
            for block in range(12):
                for role in 'KQ':
                    name=f'pico_decoder.layers.{block}.attention.{role.lower()}_proj.weight'
                    w=model.get_tensor(name).float().numpy()
                    assert w.shape==(width//3 if role=='K' else width,width),w.shape
                    seed=int(hashlib.sha256((name+r['revision']).encode()).hexdigest()[:8],16)
                    job=pool.submit(analyze_matrix,name,w,Path(tmp)/f'{role}{block}',seed)
                    tasks.append((block,role,w.shape,job))
        for block,role,shape,job in tasks:
            for estimator,metrics in job.result().items():
                if not metrics.get('analysis_complete'): print('ERROR',block,role,estimator,metrics.get('analysis_error'))
                out.write(json.dumps(dict(**r,block=block,role=role,shape=shape,estimator=estimator,metrics=metrics))+'\n')
        out.flush()

if __name__=='__main__':
    shard=sys.argv[1]
    with ProcessPoolExecutor(3) as pool, gzip.open(shard+'.jsonl.gz','wt') as out:
        for r in json.load(open('plan.json'))[shard]:
            measure(r,pool,out)
