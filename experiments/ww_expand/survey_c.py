"""Index release metadata for additional small causal LM families."""
import json,os,requests,concurrent.futures,time
from pathlib import Path
out=Path('catalog');out.mkdir(exist_ok=True)
def get(path):
    for i in range(3):
        try:
            r=requests.get('https://huggingface.co/'+path,timeout=25)
            if r.status_code in (401,403,404):return {}
            r.raise_for_status();return r.json()
        except Exception:time.sleep(1+i)
    return {}
def lookup(repo):
    uri='api/models/'+repo
    refs=get(uri+'/refs')
    tags={a['name']:a['targetCommit'] for a in refs.get('branches',[])+refs.get('tags',[])}
    m=get(uri)
    if not m:return
    def inspect(c):
        info=get(uri+'/revision/'+c)
        files=[x['rfilename'] for x in info.get('siblings',[])]
        return dict(files=files,config=get(repo+'/raw/'+c+'/config.json'))
    r=dict(repo=repo,main=m.get('sha'),refs=tags,**inspect(m['sha']))
    more=[v for n,v in sorted(tags.items()) if n!='main']
    if more:r['sample']=inspect(more[len(more)//2])
    if repo.startswith(('BAAI','mcxfrank')):
        for file in r['files']:
            if file.endswith('/config.json'):
                r['sample_config']=get(repo+'/raw/'+m['sha']+'/'+file);break
    if repo.startswith("BAAI"):
        r["tok"] = requests.get("https://huggingface.co/"+repo+"/raw/"+m['sha']+"/pretrain/iter_0250000_hf/tokenization_qwen.py",timeout=15).text[:8000]
    print(repo,len(tags),str(list(tags)[:2]),len(r['files']),str(r['files'][:4]),flush=True)
    (out/(repo.replace('/','__')+'.json')).write_text(json.dumps(r))
repos=['EleutherAI/pythia-410m-seed1', 'EleutherAI/pythia-410m-seed2', 'EleutherAI/pythia-160m-data-seed1', 'EleutherAI/pythia-160m-data-seed2', 'EleutherAI/pythia-160m-data-seed3', 'EleutherAI/pythia-160m-weight-seed1', 'EleutherAI/pythia-160m-weight-seed2', 'EleutherAI/pythia-160m-weight-seed3', 'trillionlabs/0.5B-Intermediate-Checkpoints', 'trillionlabs/Tri-0.5B-Base']
with concurrent.futures.ThreadPoolExecutor(4) as p:list(p.map(lookup,sorted(repos)))
