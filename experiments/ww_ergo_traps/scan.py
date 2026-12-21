"""Read a single Ergo block's fused attention tensor and analyze Q and K with WeightWatcher."""
from pathlib import Path
from tempfile import TemporaryDirectory
from hashlib import sha256
import json, os, re, struct, sys, time

import requests

REPO = "Amazon-FMR/Ergo-bf16"
REV = "173c7520f36aca27fd694aeb5835c42b1a182827"
BASE = f"https://huggingface.co/{REPO}/resolve/{REV}/"
WW_SHA = "8a82ea0e8c9e46c3f347499b74e16080ef19e474"


def read(part, start=None, stop=None):
    """Request [start, stop) and refuse an unbounded shard download."""
    for attempt in range(6):
        headers = {"Accept-Encoding": "identity"}
        if start is not None:
            headers["Range"] = f"bytes={start}-{stop-1}"
        try:
            with requests.get(BASE + part + "?download=true", headers=headers,
                              timeout=(25,100), stream=True) as r:
                if start is not None:
                    if r.status_code != 206 or not r.headers.get("Content-Range","").startswith(f"bytes {start}-{stop-1}/"):
                        raise IOError(f"Incorrect range, HTTP {r.status_code}")
                elif r.status_code != 200:
                    raise IOError(f"HTTP {r.status_code}")
                data = r.content
                if start is not None and len(data) != stop-start:
                    raise IOError("Incomplete range")
                return data
        except (OSError,requests.RequestException) as e:
            print(part, type(e).__name__, attempt, flush=True)
            if attempt == 5:
                raise RuntimeError(f"Failed to fetch {part} after 6 attempts") from None
            time.sleep(4*2**attempt)


def block(i,roles="KQ",rep=0):
    import numpy as np
    import torch
    from safetensors.torch import save_file
    import weightwatcher as ww
    assert 0 <= i < 64 and ww.__version__ == '0.9.3'
    assert os.environ['WW_SHA']==WW_SHA
    torch.set_num_threads(1)
    out = Path("out") / f"block_{i:02d}"
    out.mkdir(parents=True,exist_ok=True)
    key = f"layers.{i}.attention.wqkv.weight"
    expected=json.loads((Path(__file__).parent/'expected.json').read_text())[str(i)]
    file=expected['source']
    assert re.fullmatch(r'model-\d+-of-\d+\.safetensors', file)
    first = read(file,0,8)
    n = struct.unpack("<Q",first)[0]
    assert 0 < n <= 32*1024**2
    hdr = read(file,8,n+8)
    entry=json.loads(hdr)[key]
    print("Verified entry",i,entry,flush=True)
    assert entry['dtype']=='BF16' and entry['shape']==[10240,8192], entry
    a,b=entry['data_offsets']
    assert b-a == 10240*8192*2 and a>=0
    lo,hi = a+8+n,b+8+n
    raw = read(file,lo,hi)
    # Verify a second, overlapping byte range across the Q/K boundary.
    j=8192*8192*2
    assert read(file,lo+j-64,lo+j+64) == raw[j-64:j+64]
    fused = torch.frombuffer(bytearray(raw),dtype=torch.bfloat16).reshape(10240,8192)
    # Transformers ErgoAttention splits 64 query, 8 key, 8 value heads in this order.
    names={r:f"layers.{i}.attention.{r.lower()}_proj" for r in "QKV"}
    parts={names[r]+".weight":t for r,t in zip("QKV",fused.split((8192,1024,1024),dim=0))}
    manifest=dict(repo=REPO,revision=REV,block=i,attention="global" if i%4==3 else "local",
                  source=file,tensor=key,byte_start=lo,byte_stop=hi,header_sha256=sha256(hdr).hexdigest(),
                  qkv_sha256=sha256(raw).hexdigest(),q_sha256=sha256(raw[:j]).hexdigest(),
                  k_sha256=sha256(raw[j:j+1024*8192*2]).hexdigest(),weightwatcher=ww.__version__,
                  ww_sha=WW_SHA)
    with TemporaryDirectory() as tmp:
        save_file({k:t.clone() for k,t in parts.items()},str(Path(tmp)/"model.safetensors"))
        del raw,parts,fused
        watcher=ww.WeightWatcher(model=tmp)
        desc=watcher.describe()
        desc.to_csv(out/"describe.csv",index=False)
        ids={role:int(desc.loc[desc["name"]==name,"layer_id"].item()) for role,name in names.items()}
        assert len(set(ids.values()))==3 and len(desc)==3
        manifest.update(ids=ids)
        (out/"provenance.json").write_text(json.dumps(manifest,indent=2)+"\n")
        for k in ['source','revision','block','qkv_sha256','q_sha256','k_sha256','tensor','byte_start','byte_stop','header_sha256','ids']:
            assert manifest[k]==expected[k],(i,k)
        for role in roles:
            seed=20261220+1000*rep+2*i+int(role=='Q')
            np.random.seed(seed)
            torch.manual_seed(seed)
            print('WW public API',i,role,seed,flush=True)
            t0=time.monotonic()
            df=watcher.analyze(layers=[ids[role]],pl_package="sharp_mp",traps=True,ERG=True,plot=False)
            elapsed=time.monotonic()-t0
            assert len(df)==1
            r=df.iloc[0]
            assert r["name"]==names[role] and r.layer_id==ids[role]
            assert (r.M,r.N)==(1024 if role=="K" else 8192,8192)
            df.to_csv(out/f"{role}_{rep}.csv",index=False)
            assert r.num_traps==r.rand_num_spikes
            assert np.isfinite(r.rand_distance) and 0<=r.rand_distance<=np.sqrt(np.log(2))
            assert 'ERG_gap_new' in df and 'ERG_gap_old' in df
            record=dict(seed=seed,rep=rep,block=i,role=role,seconds=elapsed)
            (out/f"{role}_{rep}.json").write_text(json.dumps(record,indent=2)+chr(10))
            print('Finished',i,role,r.num_traps,r.rand_distance,r.ERG_gap_new,elapsed,flush=True)

if __name__=='__main__':
    block(int(sys.argv[1]),sys.argv[2] if len(sys.argv)>2 else "KQ",int(sys.argv[3]) if len(sys.argv)>3 else 0)
