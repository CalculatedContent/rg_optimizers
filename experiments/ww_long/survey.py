"""Read release metadata and revision inventory only. No weights or remote code."""
import json,requests,time,os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
D=Path('survey');D.mkdir(exist_ok=True)
def get(url):
 for i in range(3):
    try:
        r=requests.get('https://huggingface.co/'+url,timeout=20)
        if r.status_code==404:return {}
        r.raise_for_status()
        return r.json()
    except Exception:
        time.sleep(2**i)
 return {}
def inspect(it):
 name,repo=it
 refs=get('api/models/'+repo+'/refs')
 versions={a['name']:a['targetCommit'] for a in refs.get('branches',[])+refs.get('tags',[])}
 base=repo.removesuffix('-intermediate-checkpoints')
 meta=get('api/models/'+base)
 ln=sorted(x for x in versions if x!='main')
 obj={'repo':repo,'refs':versions,'main':meta.get('sha'),'main_files':[a['rfilename'] for a in meta.get('siblings',[])][:60],'config':get(base+'/raw/main/config.json')}
 if ln:
    sample=ln[len(ln)//2];extra=get('api/models/'+repo+'/revision/'+versions[sample])
    obj.update(sample=sample,files=[a['rfilename'] for a in extra.get('siblings',[])][:50],cfg=get(repo+'/raw/'+versions[sample]+'/config.json'))
 if len(ln)<5:
    commits=get('api/models/'+repo+'/commits/main')
    if commits:obj['commits']=[(c['id'],c['title']) for c in commits]
 (D/(name+'.json')).write_text(json.dumps(obj))
 print('SCAN',name,len(ln),ln[:3],ln[-2:],obj.get('files',[])[:8],obj['config'].get('model_type'),flush=True)
with ThreadPoolExecutor(5) as p:list(p.map(inspect,json.load(open('repos.json')).items()))
for sz in [270,450]:
 for step in [50000,350000]:
    url=f'https://docs-assets.developer.apple.com/ml-research/models/corenet/v0.1.0/openelm/pretrained/{sz}M/checkpoint_epoch_0_iter_{step-1}.pt'
    x=requests.head(url,allow_redirects=True,timeout=20)
    print('OPENELM',sz,step,x.status_code,x.headers.get('Content-Length'))
