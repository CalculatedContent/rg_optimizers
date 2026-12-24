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
 (out/('names_'+q.replace('/','__')+'.json')).write_text(json.dumps([v['id'] for v in a] if isinstance(a,list) else a))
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
 if 'model_type' not in s['config']:
    for entry in files:
        if entry.endswith('/config.json'):
            s['nested']=get(repo+'/raw/main/'+entry);break
 f.write_text(json.dumps(s))
 print('REPO',repo,len(refs),len(files),str(s['config'].get('model_type')),list(refs)[:3],flush=True)
if __name__=='__main__':
 with ThreadPoolExecutor(5) as t:
    list(t.map(names,['hai-hu/','jkminder/','allenai/olmicro','Timaeus/','pretraining-dynamics','pretraining-trajectory','TinyLlama/tiny','pretrain-ablation','HuggingFaceFW/ablation','llama-checkpoints','language-acquisition','neox-small','qwen2-style','zh-pythia','reproduction-gpt','nanochat-scaling','mini-pythia','pretrain-ladder','language-learning','llm-training-dynamics','gpt2-learning','controlled-pretraining','OLMo-training','BabyLM2026','pretraining_steps','from-scratch-ckpt','llm-pretraining','checkpoint-suite','tiny-pretraining','ablation-model','data-order','pretraining-run','scaling-suite','ckpt-trajectory','clm-pretrain','training-trajectory','GPT2-Small-checkpoint','model-ladder','-trajectory','intermediate-ckpts','checkpoint-ladder','LM-Checkpoints']))
    list(t.map(details,Path('checkD.txt').read_text().strip().split()))
