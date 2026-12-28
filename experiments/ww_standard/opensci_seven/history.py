"""Read the publisher's public inventory without loading weights or remote code."""
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen
from pathlib import Path
import time, json, re

BASE = 'https://huggingface.co'
PREFIX = 'open-sci/open-sci-ref-v0.01-0.13b-'

def read(url):
    for i in range(5):
        try:
            with urlopen(Request(BASE+url, headers={'User-Agent':'OpenSciRefInventory/1.0'}),timeout=45) as r:
                return json.load(r)
        except Exception:
            if i == 4:
                raise
            time.sleep(2**i)

def main():
    items=read("/api/models?author=open-sci&limit=1000")
    print("COMLIST", [x["id"] for x in items if '0.13b' in x["id"] and 'common' in x["id"].lower()])
    repo=PREFIX + "commoncorpus-300B-4096"
    path="/api/models/"+repo
    refs=read(path+"/refs")
    hist={}
    def commits(tag):
        v=read(path+"/commits/"+tag)
        return [(x["id"],x.get("title","")[:90]) for x in v]
    for tag in ["main","iter_0024000","iter_0026000","iter_0028000","iter_0072000"]:
        cs=commits(tag)
        print("CHAIN",tag,len(cs),cs[:4])
        for sha,title in cs:
            hist[sha]=title
    print('MISSING_REF_FILES',json.dumps(read(path+"/revision/0bbf8058088655c1b77af65f04a4e3f8b4c38fde?blobs=true")['siblings'])[:2500])
    for sha,title in list(hist.items())[:110]:
        if sha not in [q["targetCommit"] for k in ("tags","branches") for q in refs.get(k,[])]:
            files=read(path+"/revision/"+sha+"?blobs=true")["siblings"]
            print("EXTRA",sha,title,[(f['rfilename'],f.get("lfs",{}).get('sha256')) for f in files if f.get('size',0)>50000000])
    more=PREFIX+"c4-300B-4096-warmup25000-lr0.006-2"
    print('C4_CONFIG_PATH',read('/'+more+"/resolve/565aec00ace141f60fb72245a8de548cfba894e9/config.json")["_name_or_path"])
    Path("ref-inventory.json").write_text(json.dumps(hist,indent=2))

if __name__=="__main__":
    main()
