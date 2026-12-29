"""Pico replay from pinned, previously scored snapshots. No model code or inference."""
import csv
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import campaign as wwrun

PIN = "02c7d2b57be8f8f0564f7600ba2a19aace931a27"
MANIFEST = "data/weightwatcher_ladders/pico/checkpoints.csv"
DIGEST = "06d262f3d2991acf28554c2a6869a44afa26110305b48cdc56dc9fca659844c0"
WIDTH = {"tiny":96, "small":384, "medium":768}
ROLES = ["K","Q","V","O","gate","up","down"]
SOURCE = Path(os.environ.get("PICO_SOURCE", HERE.parents[2])) / MANIFEST
OUT = Path("work")
PROTOCOL = "pico-all-v1"
WW = "1bdc370e446a772f0c77f62ea8905817bab9ccc9"


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def plan():
    if digest(SOURCE) != DIGEST or wwrun.WW != WW:
        raise ValueError("Unexpected Pico source table or WeightWatcher revision")
    with SOURCE.open(newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        assert r["primary"] in ("True","False")
        r.update(step=int(r["step"]), paloma=float(r["paloma"]), primary=r["primary"]=="True")
        assert r["repo"] == "pico-lm/pico-decoder-" + r["size"]
        assert math.isfinite(r["paloma"]) and r["paloma"] > 1
        assert re.fullmatch("[a-f0-9]{40}", r["revision"])
        assert re.fullmatch("[a-f0-9]{64}", r["sha256"])
    assert len(rows) == len({r["revision"] for r in rows}) == len({r["sha256"] for r in rows}) == 382
    batches = {}
    for size, chunks in [("medium",24), ("small",12), ("tiny",8)]:
        subset = sorted((r for r in rows if r["size"]==size),key=lambda r:-r["step"])
        end = 126000 if size=="tiny" else 125000
        assert sorted(r["step"] for r in subset if r["primary"]) == list(range(0,end+1,1000))
        assert [r["step"] for r in subset if not r["primary"]] == [50000]
        if size=="tiny":
            batches["smoke"] = [subset.pop(0)]
        for i in range(chunks):
            batches[f"{size}-{i:02d}"] = subset[i::chunks]
    assert len({r["revision"] for b in batches.values() for r in b}) == sum(map(len,batches.values())) == 382
    return batches


def layout(shapes, size):
    w = WIDTH[size]
    names = {}
    def add(name, block, role, expected):
        key = "pico_decoder." + name + ".weight"
        if tuple(shapes.get(key,())) != expected:
            raise ValueError(f"Expected {key} {expected}, got {shapes.get(key)}")
        names[key] = (block,role)
    vocab = shapes["pico_decoder.embedding_proj.weight"][0]
    assert vocab > w
    add("embedding_proj",-1,"embedding",(vocab,w))
    add("de_embedding_proj",-1,"head",(vocab,w))
    for b in range(12):
        prefix = f"layers.{b}."
        for role in ROLES[:4]:
            add(prefix+"attention."+role.lower()+"_proj",b,role,(w//3 if role in ("K","V") else w,w))
        hidden = shapes["pico_decoder."+prefix+"swiglu.w_0.weight"][0]
        assert hidden > w
        # Pico applies w_2(silu(w_0(x)) * w_1(x)).
        for i,role in enumerate(ROLES[4:]):
            add(prefix+f"swiglu.w_{i}",b,role,(w,hidden) if i==2 else (hidden,w))
    extra = {k for k,v in shapes.items() if len(v)==2 and k.endswith(".weight")} - names.keys()
    if extra or len(names)!=86:
        raise ValueError(f"Unexpected learned matrix inventory {sorted(extra)}")
    return names


def init_worker():
    import torch
    import weightwatcher as ww
    torch.set_num_threads(1)
    assert ww.__version__=="0.9.5" and os.environ["WW_REF"]==WW


def matrix(job):
    from safetensors import safe_open
    path, key, b, role = job
    with safe_open(str(path),framework="pt", device="cpu") as f:
        tensor = f.get_tensor(key)
        shape = tuple(tensor.shape)
        try:
            frame = wwrun.fit(tensor,b,role,vectors=True)
            rows = frame.to_dict(orient="records")
            assert {r["ww_estimator"] for r in rows} == set(wwrun.EST) and len(rows)==2
        except Exception as ex:
            rows = [dict(ww_block=b,ww_role=role,ww_estimator=est,status="failed",alpha=None,
                         num_pl_spikes=None,gram_effective_rank=None,ww_error=wwrun.error(ex),
                         call_failure=True) for est in wwrun.EST]
        for row in rows:
            row.setdefault("call_failure",False)
            row.update(M=min(shape),N=max(shape),ww_names=key,ww_scope="native",
                       nrows=shape[0],ncols=shape[1],source_dtype=str(tensor.dtype))
    return rows


def download(r, folder):
    from huggingface_hub import hf_hub_download
    for i in range(5):
        try:
            file = Path(hf_hub_download(repo_id=r["repo"],filename="model.safetensors",
                        revision=r["revision"], cache_dir=folder, token=False,force_download=(i>0)))
            if digest(file) != r["sha256"]:
                raise ValueError("checkpoint SHA-256 mismatch")
            return file
        except Exception:
            if i==4: raise
            time.sleep(2**i)


def measure(r,pool):
    from safetensors import safe_open
    start = time.monotonic()
    with tempfile.TemporaryDirectory() as folder:
        path = download(r, folder)
        fetched = time.monotonic()
        with safe_open(str(path),framework="pt",device="cpu") as f:
            shapes = {k:f.get_slice(k).get_shape() for k in f.keys()}
        inventory = layout(shapes,r["size"])
        rows = []
        for pair in pool.map(matrix,[(str(path),k,b,role) for k,(b,role) in inventory.items()]):
            for result in pair:
                result.update(r,ww_version="0.9.5",ww_ref=WW,ww_svd_method=wwrun.SVD_METHOD,
                              ww_svd_backend="cpu",source_commit=PIN,score_source="author Paloma (step)",
                              protocol=PROTOCOL,code_commit=os.environ["GITHUB_SHA"])
                rows.append(result)
        assert len(rows)==172
    elapsed = time.monotonic()-start
    timing = dict(download_s=round(fetched-start,2),elapsed_s=round(elapsed,2),
                  call_errors=sum(x["call_failure"] for x in rows),
                  successful_fits=sum(x["status"]=="success" for x in rows))
    print("MEASURED",r["size"],r["step"],timing,flush=True)
    return rows, timing


def run(batch):
    import pandas as pd
    from concurrent.futures import ProcessPoolExecutor
    todo = plan()[batch]
    OUT.mkdir(exist_ok=True)
    records, rows = [], []
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=3, initializer=init_worker) as pool:
        for r in todo:
            try:
                result, timing = measure(r,pool)
                records.append(dict(**r,**timing,rows=len(result)))
                rows.extend(result)
            except Exception as ex:
                print("SKIPPED", r["size"], r["step"], type(ex).__name__,flush=True)
                records.append(dict(**r,rows=0,error=type(ex).__name__))
                if batch=="smoke": raise
    (OUT/"records.json").write_text(json.dumps(records,indent=2,allow_nan=False)+"\n")
    df = pd.DataFrame(rows)
    if len(df):
        df.to_parquet(OUT/"metrics.parquet",compression="zstd",index=False)
    if batch=="smoke":
        valid = df[(df.status=="success") & (df.alpha>1) & (df.num_pl_spikes>0)]
        assert not df.call_failure.any(),df.ww_error.value_counts().head().to_dict()
        assert df.gram_effective_rank.gt(0).all() and df.num_traps.ge(0).all()
        assert all(set(ROLES)<=set(valid[valid.ww_estimator==e].ww_role) for e in wwrun.EST)
        assert any("entropy" in c and ("_u_" in c or "_v_" in c or "vec" in c) for c in df)
    print("SHARD",batch,len(rows),"rows in",round(time.monotonic()-start,1),"seconds")


if __name__=="__main__":
    groups = plan()
    if sys.argv[1]=="plan":
        print("382 distinct checkpoints, 379 size-step pairs, 376 post-init primary, no inference")
        if "GITHUB_OUTPUT" in os.environ:
            with open(os.environ["GITHUB_OUTPUT"],"a") as f:
                print("shards="+json.dumps([k for k in groups if k!="smoke"]),file=f)
    else:
        run(sys.argv[1])
