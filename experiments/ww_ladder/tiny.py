from pathlib import Path
import torch,hashlib,json,sys,os,concurrent.futures as cf
from ladder.metrics import analyze_matrix
torch.set_num_threads(1)
def stateof(f):
 if f.suffix=='.safetensors':
  from safetensors.torch import load_file
  return dict(model=load_file(str(f)),step=int(f.stem.split('-')[-1]))
 return torch.load(f,map_location='cpu',weights_only=True,mmap=True)
def measure(job):
 f,key,part=job
 state=stateof(f)['model']
 w=state[key]
 name=key
 if part:
  w=w.chunk(3,0)['QKV'.index(part)]
  name=key.replace('qkv',part)
 out=Path('out')/f.stem/name
 seed=int(hashlib.sha256((('Dan44788/NSTS/' if f.suffix=='.safetensors' else 'SlayerLab/gollem-v5-ckpts/')+name).encode()).hexdigest()[:8],16)
 r=analyze_matrix(name,w.float().numpy(),out,seed)
 print(f,name,[(v.get('alpha'),v.get('analysis_error')) for v in r.values()],flush=True)
 return all(v.get('analysis_complete') for v in r.values())
def run(f):
 f=Path(f)
 c=stateof(f)
 state=c['model']
 jobs=[(f,k,p) for k,v in state.items() if v.ndim==2 for p in (['Q','K','V',''] if k.endswith('qkv.weight') else [''])]
 assert jobs and any('q_proj' in k or p=='Q' for _,k,p in jobs)
 jobs.sort(key=lambda j:not j[2])
 root=Path('out')/f.stem
 root.mkdir(exist_ok=True,parents=True)
 (root/'inventory.json').write_text(json.dumps(dict(step=c.get('step'),shapes={k:list(v.shape) for k,v in state.items()},count=len(jobs))))
 with cf.ProcessPoolExecutor(int(os.getenv('WORKERS','3'))) as pool:
  ok=list(pool.map(measure,jobs))
 return all(ok)

def get(i):
 import requests,time
 repo,sha,path,size,digest=json.load(open('tiny.json'))[i]
 token=os.environ.get('HF_TOKEN') if i<247 else None
 url=f'https://huggingface.co/{repo}/resolve/{sha}/{path}'
 f=Path(path.replace('/','__').replace('__model.safetensors','.safetensors'))
 for n in range(4):
  try:
   h=hashlib.sha256()
   with requests.get(url,headers={'Authorization':'Bearer '+token} if token else {},stream=True,timeout=(20,120)) as r:
    if r.status_code in (401,403) and i<247: raise PermissionError('NSTS authorization required')
    r.raise_for_status()
    with f.open('wb') as out:
     for b in r.iter_content(1024*1024):
      h.update(b);out.write(b)
   assert f.stat().st_size==size and h.hexdigest()==digest
   return f
  except PermissionError: raise
  except Exception:
   if n==3: raise RuntimeError('download failed '+path) from None
   time.sleep(5*(n+1))
if __name__=='__main__':
 import traceback
 failures=[]
 for i in range(int(sys.argv[1]),int(sys.argv[2])):
  f=None
  try:
   f=get(i)
   print('VERIFIED',i,f,flush=True)
   if not run(f): failures.append(i)
  except PermissionError:
   print('NSTS gated');sys.exit(2)
  except Exception:
   traceback.print_exc();failures.append(i)
  finally:
   if f: f.unlink(missing_ok=True)
 if failures: raise RuntimeError(str(failures))
