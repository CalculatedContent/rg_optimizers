"""Read the publisher's public inventory without loading weights or remote code."""
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen
from pathlib import Path
import time, json, re

BASE = 'https://huggingface.co'
PREFIX = 'open-sci/open-sci-ref-v0.01-1.3b-'

def read(url):
    for i in range(5):
        try:
            with urlopen(Request(BASE+url, headers={'User-Agent':'OpenSciRefInventory/1.0'}),timeout=45) as r:
                return json.load(r)
        except Exception:
            if i == 4:
                raise
            time.sleep(2**i)

def one(x):
    repo, sha, tags=x
    assert re.fullmatch('[a-f0-9]{40}',sha)
    obj=read('/api/models/'+repo+'/revision/'+sha+'?blobs=true')
    assert obj['sha']==sha
    files={v['rfilename']:v for v in obj['siblings']}
    w=files.get('model.safetensors',{})
    result=dict(slug=repo.removeprefix(PREFIX),sha=sha,tags=tags,weight=w.get('lfs',{}).get('sha256'),
                size=w.get('size'),config=files.get('config.json',{}).get('blobId'),
                tokenizer=files.get('tokenizer.json',{}).get('blobId'))
    if not result['weight']:
        print('MISSING', repo,tags,sha,[(v['rfilename'],v.get('size')) for v in files.values()],flush=True)
    return result

def main():
    all_models=read('/api/models?author=open-sci&limit=1000')
    repos=sorted(x['id'] for x in all_models if x['id'].startswith(PREFIX) and '-300B-4096' in x['id'])
    print('LIST',repos,flush=True)
    assert 1<=len(repos)<=25
    tasks=[]; configs={}
    for repo in repos:
        refs=read('/api/models/'+repo+'/refs')
        groups={}
        for category in ['tags','branches']:
            for item in refs.get(category,[]):
                groups.setdefault(item['targetCommit'],[]).append(item['name'])
        assert 1<=len(groups)<=150
        print('COUNT',repo,len(groups),flush=True)
        tasks.extend((repo,sha,tags) for sha,tags in groups.items())
        for sha,tags in groups.items():
            if 'main' in tags or 'iter_0002000' in tags:
                cfg=read('/'+repo+'/resolve/'+sha+'/config.json')
                configs[sha]=cfg
                print('CONFIG',repo,tags,json.dumps(cfg),flush=True)
    with ThreadPoolExecutor(4) as pool:
        data=list(pool.map(one,tasks))
    Path('ref-inventory.json').write_text(json.dumps(dict(rows=data,configs=configs),indent=2)+'\n')
    import base64, gzip
    encoded=base64.b64encode(gzip.compress(json.dumps(data).encode())).decode()
    for i in range(0,len(encoded),2500):
        print("DATA",i,encoded[i:i+2500])
    print('TOTAL',len(data),'DISTINCT',len(set(r['weight'] for r in data if r['weight'])))

if __name__=='__main__':
    main()

