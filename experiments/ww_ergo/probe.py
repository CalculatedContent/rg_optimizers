import requests,struct,json,sys
repo="Amazon-FMR/Ergo-bf16"
meta=requests.get(f"https://huggingface.co/api/models/{repo}?blobs=true",timeout=40)
meta.raise_for_status()
meta=meta.json()
print(meta["sha"])
def fetch(f,a=None,b=None):
    url=f"https://huggingface.co/{repo}/resolve/{meta['sha']}/{f}?download=true"
    h={"Accept-Encoding":"identity"}
    if a is not None: h["Range"]=f"bytes={a}-{b}"
    with requests.get(url,headers=h,stream=True,timeout=40) as r:
        print(f,r.status_code,r.headers.get("content-range"),r.headers.get("content-length"))
        if r.status_code not in (200,206): raise RuntimeError(r.status_code)
        if a is not None:
            if r.status_code==200 and a: raise ValueError("Full file response")
            return r.raw.read(b-a+1)
        return r.content
names=[r['rfilename'] for r in meta["siblings"]]
print([n for n in names if not n.endswith('.safetensors')][:50])
cfg=json.loads(fetch('config.json'))
print(cfg)
idx=json.loads(fetch('model.safetensors.index.json'))['weight_map']
print("Example keys",list(idx)[:14])
print("Attention keys",[(k,v) for k,v in idx.items() if ('attn' in k or 'attention' in k)][:18])
for f in [n for n in names if n.endswith('.safetensors')][:2]:
    data=fetch(f,0,1024*1024-1)
    length=struct.unpack("<Q",data[:8])[0]
    header=json.loads(data[8:length+8])
    print(length,list(header)[:9],{k:v for k,v in header.items() if 'attention' in k or 'attn' in k})
    with open(f+'.json','w') as o:json.dump(header,o)
    data2=fetch(f,8+length+102400,8+length+102400+19999)
    assert data2==data[8+length+102400:8+length+102400+20000]
with open("info.json","w") as f: json.dump(dict(sha=meta['sha'],cfg=cfg,idx=idx,files=meta['siblings']),f)
