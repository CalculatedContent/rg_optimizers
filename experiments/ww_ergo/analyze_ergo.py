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


def prepare():
    index = json.loads(read("model.safetensors.index.json"))["weight_map"]
    cfg = json.loads(read("config.json"))
    assert [cfg[k] for k in ["num_hidden_layers","hidden_size","num_attention_heads",
                             "num_key_value_heads","head_dim","global_attention_every_n_layers"]] == [64,8192,64,8,128,4]
    mapping={f"layers.{i}.attention.wqkv.weight":index[f"layers.{i}.attention.wqkv.weight"] for i in range(64)}
    Path("index.json").write_text(json.dumps(mapping, indent=2)+"\n")
    Path("config.json").write_text(json.dumps(cfg, indent=2)+"\n")


def block(i):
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
    file = json.loads(Path("index.json").read_text())[key]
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
        selected=[ids["K"],ids["Q"]]
        for pkg in ("ww","sharp_mp"):
            print("WeightWatcher.analyze",i,selected,pkg,flush=True)
            df=watcher.analyze(layers=selected.copy(), pl_package=pkg, plot=False)
            assert sorted(df.layer_id.tolist())==sorted(selected)
            for role,m in [("K",1024),("Q",8192)]:
                r=df.loc[df.layer_id==ids[role]].iloc[0]
                assert r["name"]==names[role] and (r.M,r.N)==(m,8192)
            df.to_csv(out/f"{pkg}.csv",index=False)
            print(i,pkg,df[["name","alpha","num_pl_spikes","status"]].to_dict("records"),flush=True)
        esds={}
        for role,m in [("K",1024),("Q",8192)]:
            x=np.sort(np.asarray(watcher.get_ESD(layer=ids[role]),dtype=np.float64))
            assert x.shape==(m,) and np.isfinite(x).all() and x[0]>=0
            assert np.isclose(x[-1],df.loc[df.layer_id==ids[role],"lambda_max"].item(),rtol=1e-12,atol=0)
            esds[role]=x
        np.savez_compressed(out/"spectra.npz",**esds)
        print("Complete",i,flush=True)


if __name__=="__main__":
    if sys.argv[1]=="prepare":
        prepare()
    else:
        block(int(sys.argv[1]))
