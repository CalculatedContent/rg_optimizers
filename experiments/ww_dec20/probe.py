import requests, struct, json, re
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
D=Path('out')
D.mkdir(exist_ok=True)
models={'glimmer':'meta-models/Muse-Glimmer-1.5-30B','intellect':'PrimeIntellect/INTELLECT-4-BF16',
        'cascade':'nvidia/Nemotron-Labs-Cascade-3-30B-A3B','relic':'GeneralReasoning/Relic-Y2K-20B-Chat',
        'hydra':'perplexity-ai/hydra-1-flash','matilda':'Maincode/Matilda-Quokka-1-40B',
        'smol':'HuggingFaceSwarms/SmolSwarm-9B','noema':'sabicap/sabi-noema-1.5'}
def get(repo,file=None,start=None,n=None):
    url='https://huggingface.co/'+repo
    h={"Accept-Encoding":"identity"}
    if start is not None:h['Range']=f'bytes={start}-{start+n-1}'
    with requests.get(url,headers=h,timeout=(20,45),stream=True) as r:
        if start is not None:
            if r.status_code!=206:raise IOError(f"HTTP {r.status_code} {file}")
            return r.raw.read(n)
        if r.status_code!=200:raise IOError(f"HTTP {r.status_code} {file}")
        return r.json()
def write(name,o):
    (D/(name+'.json')).write_text(json.dumps(o,indent=1))
def probe(item):
    key,repo=item
    try:
        m=get(f'api/models/{repo}?blobs=true')
        b=f"{repo}/resolve/{m['sha']}/"
        info={k:m.get(k) for k in ('id','sha','gated','createdAt','lastModified','downloads','likes','safetensors','tags','siblings')}
        write(key+'-meta',info)
        cfg=get(b+'config.json','config')
        write(key+'-config',cfg)
        files=[e['rfilename'] for e in m['siblings']]
        if 'model.safetensors.index.json' in files:
            idx=get(b+'model.safetensors.index.json','index')['weight_map']
        else:idx={}
        matched={k:v for k,v in idx.items() if re.search('attn|attention|mixer|qkv|q_proj|k_proj|wq|wk',k,re.I)}
        write(key+'-index', matched if matched else idx)
        cand=[v for k,v in matched.items() if not re.search(r'vision|visual|audio',k)]+list(idx.values())+[f for f in files if f.endswith('safetensors')]
        print(key,info['id'],len(idx),len(matched),list(matched)[:7],flush=True)
        for i,f in enumerate(list(dict.fromkeys(cand))[:2]):
            u=b+f+'?download=true'
            n=struct.unpack('<Q',get(u,f,0,8))[0]
            assert n<100000000
            hdr=json.loads(get(u,f,8,n))
            write(key+'-header'+str(i),{'name':f,'header':{q:v for q,v in hdr.items() if q in matched or not matched}})
    except Exception as e:
        print(key,type(e).__name__,str(e)[:80] if type(e)==OSError else '', flush=True)
with ThreadPoolExecutor(6) as ex:list(ex.map(probe,models.items()))
for tag in ['text-generation','image-text-to-text']:
    try:
        data=get(f'api/models?pipeline_tag={tag}&sort=trendingScore&limit=200')
        write('top-'+tag,[{k:x.get(k) for k in ['id','createdAt','likes','downloads','trendingScore','pipeline_tag','library_name']} for x in data])
    except Exception: pass
