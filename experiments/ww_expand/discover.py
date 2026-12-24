"""Index public model releases through the HF Hub metadata APIs. Never execute repository code."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json,requests,time,re
out=Path("index");out.mkdir(exist_ok=True)
def get(u,**params):
 for i in range(3):
    try:
        r=requests.get('https://huggingface.co/'+u,params=params,timeout=24)
        if r.status_code in [400,401,403,404,422]:return {'error':r.status_code,'detail':r.text[:150]}
        r.raise_for_status();return r.json()
    except Exception:time.sleep(3**i)
 return {}
def full(term):
 a=get('api/search/full-text',q=term,limit=100,type='model')
 (out/('search_'+term+'.json')).write_text(json.dumps(a))
 print('SEARCH',term,str(a)[:165],flush=True)
def names(q):
 a=get('api/models',search=q,limit=150,sort='downloads',direction=-1)
 (out/('names_'+q+'.json')).write_text(json.dumps([v['id'] for v in a] if isinstance(a,list) else a))
def details(repo):
 f=out/(repo.replace('/','__')+'.json')
 v=get('api/models/'+repo+'/refs')
 refs={a['name']:a['targetCommit'] for a in v.get('branches',[])+v.get('tags',[])}
 b=get('api/models/'+repo)
 files=[a['rfilename'] for a in b.get('siblings',[])]
 s={'repo':repo,'main':b.get('sha'),'refs':refs,'files':files,'gated':b.get('gated'),'config':get(repo+'/raw/main/config.json')}
 if len(refs)<6 and len(files)<35 and b.get("sha"):
    a=get('api/models/'+repo+'/commits/main')
    if isinstance(a,list):s['history']=[(x['id'],x['title']) for x in a]
 if len(refs)>1:
    t=[k for k in refs if k!='main']; tag=t[len(t)//2]
    m=get('api/models/'+repo+'/revision/'+refs[tag])
    s.update(sample=tag,sample_files=[a['rfilename'] for a in m.get('siblings',[])][:50],cfg=get(repo+'/raw/'+refs[tag]+'/config.json'))
 f.write_text(json.dumps(s))
 print('REPO',repo,len(refs),len(files),str(s['config'].get('model_type')),list(refs)[:3],flush=True)
if __name__=='__main__':
 with ThreadPoolExecutor(5) as t:
    list(t.map(full,['"intermediate checkpoints"','"intermediate checkpoints" "pretraining"','"learning dynamics"','"pretraining dynamics"','"training dynamics"','"checkpoints" "tokens" "pretraining"','"scaling laws" "checkpoints"','"checkpoints" "step" "pythia"','"pre-training checkpoints"','"pretraining checkpoints"','"pre-training dynamics"','"checkpoint suite"','"intermediate checkpoints" "GPT"','"intermediate checkpoints" "Llama"']))
    list(t.map(names,['TinyLlama/TinyLlama-1.1B-intermediate','OLMo-core','gpt2-small','intermediate-checkpoints','pretraining-checkpoints','pretrain_checkpoints','intermediate-step','intermediate_checkpoints','learning-dynamics','scaling-laws','seedling-','BabyLM','checkpoints-','nanoGPT','LLM360','dclm-','modded-nanogpt','cosmo-1b','OpenLM-','cerebras-gpt','minipile','TinyStories','SambaLingo','OpenCoder-','OLMoE','small-lm','MicroLM','llm-jp-3-150m','BLOOM-560m']))
    list(t.map(details,Path('candidates.txt').read_text().strip().split()))
