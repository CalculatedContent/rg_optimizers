"""Public WeightWatcher K/Q analysis for five recent language-model releases.

Requests only the relevant BF16 tensors. Never imports remote model code.
"""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import json, os, re, struct, sys, time
import requests

HERE=Path(__file__).resolve().parent
PLAN=json.loads((HERE/'plan.json').read_text())
WW_SHA="8a82ea0e8c9e46c3f347499b74e16080ef19e474"
GROUPS={'relic':6,'matilda':6,'glimmer':5,'intellect':2,'cascade':1}

def byte_range(model,shard,a,b):
    p=PLAN[model]
    assert re.fullmatch(r'model-\d+-of-\d+\.safetensors',shard)
    size=p['shard_size'][shard]
    assert 0<=a<b<=size
    url=f"https://huggingface.co/{p['repo']}/resolve/{p['rev']}/{shard}?download=true"
    h={'Accept-Encoding':'identity','Range':f'bytes={a}-{b-1}'}
    for attempt in range(7):
        try:
            with requests.get(url,headers=h,timeout=(25,130),stream=True) as r:
                if r.status_code!=206 or r.headers.get('Content-Range')!=f'bytes {a}-{b-1}/{size}':
                    raise IOError(f"HTTP {r.status_code}")
                raw=r.content
                if len(raw)!=b-a:raise IOError('incomplete range')
                return raw
        except (OSError,requests.RequestException) as ex:
            print(model,shard,'retry',attempt,type(ex).__name__,flush=True)
            if attempt==6: raise RuntimeError(f'Failed to read {shard} [{a},{b})') from None
            time.sleep(min(80,5*2**attempt))

@lru_cache(maxsize=16)
def header(model,f):
    start=byte_range(model,f,0,65536)
    length=struct.unpack('<Q',start[:8])[0]
    assert 0<length<200_000_000
    end=8+length
    data=start[8:end] if end<=len(start) else start[8:]+byte_range(model,f,len(start),end)
    return end,json.loads(data),sha256(data).hexdigest()

def block(task):
    import torch
    from safetensors.torch import save_file
    import weightwatcher as ww
    import numpy as np
    torch.set_num_threads(1)
    assert ww.__version__=='0.9.3' and os.environ['WW_SHA']==WW_SHA
    model,i=task
    p=PLAN[model]
    spec=p['blocks'][str(i)]
    print('Starting',model,i,spec['type'],flush=True)
    out=Path('out')/model/f'{i:02d}'
    out.mkdir(parents=True,exist_ok=True)
    meta={'block':i,'repo':p['repo'],'revision':p['rev'],'kind':spec['type'],'ww_version':ww.__version__,
          'ww_commit':WW_SHA,'sources':{},'projections':{}}
    tensors={}
    names={}
    for tag,d in spec['weights'].items():
        f,name=d['file'],d['name']
        offset,h,digest=header(model,f)
        entry=h[name]
        assert entry['shape']==d['shape'] and entry['dtype']=='BF16',(name,entry)
        a,b=[v+offset for v in entry['data_offsets']]
        assert b-a==2*np.prod(d['shape'])
        raw=byte_range(model,f,a,b)
        meta['sources'][tag]=dict(file=f,tensor=name,sha256=sha256(raw).hexdigest(),
                                   header_sha256=digest,byte_start=a,byte_stop=b,shape=d['shape'])
        w=torch.frombuffer(bytearray(raw),dtype=torch.bfloat16).reshape(d['shape'])
        del raw
        if tag=='QKV':
            # Quokka uses Qwen3.5 Gated DeltaNet. Its packed Q, K, V are contiguous.
            assert model=='matilda' and d['shape']==[10240,5120]
            q,k,v=w.split([2048,2048,6144],dim=0)
            parts={'Q':q,'K':k}
        elif model=='matilda' and tag=='Q':
            # In full attention each head stores 256 Q rows followed by 256 gate rows.
            assert d['shape']==[12288,5120]
            q,gate=w.reshape(24,512,5120).chunk(2,dim=1)
            parts={'Q':q.contiguous().view(6144,5120)}
        else:
            parts={tag:w}
        for role,t in parts.items():
            label=name.removesuffix('.weight') if tag!='QKV' else name.removesuffix('in_proj_qkv.weight')+role.lower()+'_proj'
            assert role not in names and label not in names.values()
            names[role]=label
            tensors[label+'.weight']=t.clone()
            meta['projections'][role]=dict(name=label,source=tag,shape=list(t.shape),
                sha256=sha256(t.contiguous().view(torch.uint8).numpy()).hexdigest())
        del parts,t,w
    with TemporaryDirectory() as tmp:
        save_file(tensors,str(Path(tmp)/'model.safetensors'))
        del tensors
        watcher=ww.WeightWatcher(model=tmp)
        desc=watcher.describe()
        desc.to_csv(out/'describe.csv',index=False)
        assert set(desc.name)==set(names.values()),desc[['name','M','N']]
        esds={}
        for role,label in names.items():
            layer=int(desc.loc[desc.name==label,'layer_id'].item())
            meta['projections'][role]['id']=layer
            shape=sorted(meta['projections'][role]['shape'])
            for package in ('ww','sharp_mp'):
                df=watcher.analyze(layers=[layer],pl_package=package,plot=False)
                assert len(df)==1
                r=df.iloc[0]
                assert r['name']==label and r.layer_id==layer and [r.M,r.N]==shape
                df.to_csv(out/f'{role}_{package}.csv',index=False)
                print(model,i,role,package,r.status,r.alpha,flush=True)
            x=np.sort(np.asarray(watcher.get_ESD(layer=layer),dtype=np.float64))
            assert x.shape==(shape[0],) and np.isfinite(x).all() and x[0]>=0
            assert np.isclose(x[-1],r.lambda_max,rtol=1e-12,atol=0)
            esds[role]=x
        (out/'meta.json').write_text(json.dumps(meta,indent=2)+'\n')
        np.savez_compressed(out/'spectra.npz',**esds)
    return i

def tasks(model,j):
    n=GROUPS[model]
    assert 0<=j<n
    if model=='matilda':
        blocks=list(range(j*16,(j+1)*16))
        blocks.sort(key=lambda i:0 if i%4==3 else 1)
    else:
        blocks=sorted(int(i) for i in PLAN[model]['blocks'])[j::n]
    return [(model,i) for i in blocks]

if __name__=='__main__':
    model,j=sys.argv[1].split('-')
    items=tasks(model,int(j))
    if len(sys.argv)>2:
        subset=set(map(int,sys.argv[2].split(',')))
        items=[t for t in items if t[1] in subset]
    assert items
    print(items)
    with ProcessPoolExecutor(max_workers=4) as pool:
        print('Completed blocks',list(pool.map(block,items)))
