"""Pinned full decoder ladders: inventory, per-checkpoint evaluation, immutable HF returns."""
import os, sys, re, json, hashlib, time, random, tempfile, shutil, zipfile, math, subprocess
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from huggingface_hub import HfApi, hf_hub_download, CommitOperationAdd
import requests

HERE=Path(__file__).resolve().parent
SYS=HERE.parent
sys.path.insert(0,str(SYS))
DATASET="charlesmartin14/weightwatcher-pretraining-ladders"
TYPE=dict(repo_id=DATASET,repo_type="dataset")
RUN=os.environ.get("ORIGINAL_RUN",os.environ["GITHUB_RUN_ID"])
COMMIT=os.environ["GITHUB_SHA"]
ORIGINAL_COMMIT=os.environ.get("ORIGINAL_COMMIT",COMMIT)
ALLOWED={COMMIT,ORIGINAL_COMMIT}
PREFIX=f"ww_standard/ettin_openelm_full/{RUN}"
API=HfApi(token=os.environ.get("HF_TOKEN"))
WW="1bdc370e446a772f0c77f62ea8905817bab9ccc9"
CONF=dict(splits=dict(test=dict(dataset="Salesforce/wikitext",revision="b08601e04326c79dfdd32d625aee71d232d685c3",file="wikitext-2-raw-v1/test-00000-of-00001.parquet",column="text")))
ETTIN=[("17m",17,7),("32m",32,10),("68m",68,19),("150m",150,22),("400m",400,28),("1b",1000,28)]
APPLE=[("270M",270,16),("450M",450,20),("1.1B",1100,28),("3B",3000,36)]
def dump(obj): return json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+"\n"
def digest(path):
    with open(path,"rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()
def retry(fn):
    for attempt in range(8):
        try: return fn()
        except Exception as ex:
            if attempt==7 or isinstance(ex,(AssertionError,ValueError)) or getattr(getattr(ex,"response",None),"status_code",None) in (401,403): raise
            time.sleep(min(90,2**attempt)+random.random()*4)
def index():
    info=retry(lambda:API.repo_info(**TYPE))
    return info.sha,{s.rfilename for s in info.siblings}
def get(key,revision):
    return Path(retry(lambda:hf_hub_download(**TYPE,filename=key,revision=revision,token=os.environ.get("HF_TOKEN"))))
def publish(files,description):
    def save():
        rev,existing=index()
        overlap=set(files)&existing
        if overlap:
            assert overlap==set(files),"Mixed publication, stop"
            assert all(digest(get(k,rev))==digest(p) for k,p in files.items()),"Refuse overwrite"
            return rev
        ops=[CommitOperationAdd(path_in_repo=k,path_or_fileobj=str(p)) for k,p in files.items()]
        return API.create_commit(**TYPE,operations=ops,parent_commit=rev,commit_message=f"Ladders {RUN} {description}").oid
    rev=retry(save)
    assert all(digest(get(k,rev))==digest(p) for k,p in files.items())
    print("HF_VERIFIED",description,rev,flush=True)
    return rev

def file_meta(s):
    lfs=getattr(s,"lfs",None)
    return dict(path=s.rfilename,bytes=s.size,lfs=getattr(lfs,"sha256",None),blob=s.blob_id)
def select_files(info):
    siblings={s.rfilename:s for s in info.siblings}
    w=[s for n,s in siblings.items() if re.fullmatch(r"model(?:-\d+-of-\d+)?\.safetensors",n)]
    if not w: w=[s for n,s in siblings.items() if re.fullmatch(r"pytorch_model(?:-\d+-of-\d+)?\.bin",n)]
    if not w: return [],[]
    names=["config.json","tokenizer.json","model.safetensors.index.json","pytorch_model.bin.index.json"]
    return [file_meta(s) for s in sorted(w,key=lambda s:s.rfilename)],[file_meta(siblings[n]) for n in names if n in siblings]
def ettin_plan(size,nominal,depth):
    repo=f"jhu-clsp/ettin-decoder-{size}"
    main=retry(lambda:API.model_info(repo,files_metadata=True))
    refs=retry(lambda:API.list_repo_refs(repo)).tags
    tags=[]
    for t in refs:
        m=re.fullmatch(r"(step|ext|decay)[-_]?(\d+)",t.name,re.I)
        if m: tags.append((m[1].lower(),int(m[2]),t.name,t.target_commit))
        else:
            print("UNCLASSIFIED_TAG",repo,t.name,t.target_commit,flush=True)
            tags.append(("other",0,t.name,t.target_commit))
    assert tags,f"No training tags on {repo}"
    tags.sort(key=lambda t:({"step":0,"ext":1,"decay":2,"other":3}[t[0]],t[1],t[2]))
    tags.append(("main",0,"main",main.sha))
    def fetch(t):
        phase,step,tag,sha=t
        info=main if tag=="main" else retry(lambda:API.model_info(repo,revision=sha,files_metadata=True))
        assert info.sha==sha,(repo,tag,sha,info.sha)
        w,files=select_files(info)
        tok=next((f for f in files if f["path"]=="tokenizer.json"),None)
        tokrev=sha
        if not tok:
            tok=next((file_meta(s) for s in main.siblings if s.rfilename=="tokenizer.json"),None)
            tokrev=main.sha
        row=dict(family="ettin",model=f"Ettin-{size}",repo=repo,nominal_M=nominal,depth=depth,tag=tag,phase=phase,step=step,unit="step",sha=sha,main=main.sha,context="256",bos="50281",architecture="modernbert-decoder",weights=w,files=files,tokenizer=tok,tokenizer_revision=tokrev)
        if not w: row["gap"]="Publisher tag has no weights"
        elif not any(f["path"]=="config.json" for f in files) or tok is None: row["gap"]="Missing pinned configuration or tokenizer"
        return row
    with ThreadPoolExecutor(max_workers=5) as pool: rows=list(pool.map(fetch,tags))
    # Preserve aliases in the plan; fit once only for exactly the same pinned commit.
    seen={}
    for r in rows:
        if not r.get("gap"):
            if r["sha"] in seen: r["alias_of"]=seen[r["sha"]]
            else: seen[r["sha"]]=r["tag"]
    return rows

def apple_plan():
    import apple
    rows=[]
    for size,nominal,depth in APPLE:
        model="OpenELM-"+size
        for t in apple.rows(model)+[dict(model=model,step=350000,revision=apple.BASE+size+"/checkpoint_average.pt")]:
            phase="average" if "average" in t["revision"] else "step"
            url=t["revision"]
            row=dict(family="openelm",model=model,repo="apple/"+size,nominal_M=nominal,depth=depth,tag="average" if phase=="average" else str(t["step"]),phase=phase,step=t["step"],unit="step",sha=hashlib.sha256(url.encode()).hexdigest(),sha_kind="URL identity, not weight digest",revision=url,context="256",bos="1",architecture="openelm")
            # Apple's official numbered checkpoints and averaging release are distinct.
            try:
                response=retry(lambda:requests.head(url,allow_redirects=True,timeout=45))
                if response.status_code==404: row["gap"]="Publisher URL returns 404"
                elif response.ok:
                    row["source_bytes"]=int(response.headers.get("Content-Length","0"))
                    row["etag"]=response.headers.get("ETag")
                    row["modified"]=response.headers.get("Last-Modified")
                else: row["head_status"]=response.status_code
            except Exception as ex: row["head_error"]=str(ex)[:240]
            rows.append(row)
    return rows

def output_plan(obj,rev,p,missing_only=False):
    _,existing=index()
    rows=obj["rows"]
    def needed(shards):
        selected=[i for i,sh in enumerate(shards) if not missing_only or any(key(rows[idx]) not in existing for idx in sh)]
        return json.dumps(selected or [-1])
    with open(os.environ["GITHUB_OUTPUT"],"a") as f:
        print("revision="+rev,file=f)
        print("digest="+digest(p),file=f)
        print("smoke="+needed(obj["smoke"]),file=f)
        for family,shards in obj["shards"].items(): print(family+"="+needed(shards),file=f)

def plan():
    rev,existing=index()
    if PREFIX+"/plan.json" in existing:
        p=get(PREFIX+"/plan.json",rev)
        obj=json.loads(p.read_text())
        assert obj["code"] in ALLOWED and obj["ww_commit"]==WW
        output_plan(obj,rev,p,True)
        print("REUSED_FROZEN_PLAN",rev,flush=True)
        return
    rows=[]
    for size,n,d in ETTIN: rows.extend(ettin_plan(size,n,d))
    rows.extend(apple_plan())
    for i,r in enumerate(rows): r["index"]=i
    groups=defaultdict(list)
    for r in rows:
        if not r.get("gap") and not r.get("alias_of"): groups[r["model"]].append(r["index"])
    smoke=[]; shards={"ettin":[],"openelm":[]}
    for model,ids in groups.items():
        row=rows[ids[0]]
        smoke.append([ids[0]])
        n={17:18,32:16,68:12,150:8,270:2,400:5,450:2,1000:3,1100:1,3000:1}[row["nominal_M"]]
        for j in range(1,len(ids),n): shards[row["family"]].append(ids[j:j+n])
    assert len(smoke)==10, "One or more ladders has no accessible checkpoint"
    assert all(0<len(s)<=256 for s in shards.values()),"GitHub matrix limit"
    obj=dict(rows=rows,smoke=smoke,shards=shards,config=CONF,ww_commit=WW,code=COMMIT)
    p=Path("plan.json"); p.write_text(dump(obj))
    rev=publish({PREFIX+"/plan.json":p},"frozen source inventory")
    output_plan(obj,rev,p,True)
    for model in groups:
        all_rows=[r for r in rows if r["model"]==model]
        print(model,"published",len(all_rows),"unique",len(groups[model]),"gaps",sum(bool(r.get("gap")) for r in all_rows),flush=True)

def read_plan():
    p=get(PREFIX+"/plan.json",os.environ["PLAN_REV"])
    assert digest(p)==os.environ["PLAN_HASH"]
    obj=json.loads(p.read_text())
    assert obj["code"] in ALLOWED and obj["ww_commit"]==WW
    return obj

def verify_file(path,meta):
    if meta["bytes"] is not None: assert path.stat().st_size==meta["bytes"],meta["path"]
    if meta["lfs"]: assert digest(path)==meta["lfs"],meta["path"]
    else:
        h=hashlib.sha1()
        h.update(f"blob {path.stat().st_size}\0".encode())
        with path.open("rb") as f:
            for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
        assert h.hexdigest()==meta["blob"],meta["path"]

def load_model(r,folder):
    import apple, ettin
    if r["family"]=="openelm":
        if r.get("source_bytes"):
            assert shutil.disk_usage(folder).free > r["source_bytes"]+512*1024**2,"Not enough free disk for exact source checkpoint"
        if r.get("etag") or r.get("modified"):
            res=retry(lambda:requests.head(r["revision"],allow_redirects=True,timeout=60))
            res.raise_for_status()
            if r.get("etag"): assert res.headers.get("ETag")==r["etag"]
            if r.get("modified"): assert res.headers.get("Last-Modified")==r["modified"]
        m,tok=apple.load(r,folder)
        return m,tok,apple.projections
    folder.mkdir(exist_ok=True,parents=True)
    for meta in r["weights"]+r["files"]:
        p=Path(retry(lambda:hf_hub_download(r["repo"],meta["path"],revision=r["sha"],local_dir=folder,token=False)))
        verify_file(p,meta)
    tok=r["tokenizer"]
    if not (folder/"tokenizer.json").exists():
        p=Path(retry(lambda:hf_hub_download(r["repo"],tok["path"],revision=r["tokenizer_revision"],local_dir=folder,token=False)))
    verify_file(folder/"tokenizer.json",tok)
    r["tokenizer_sha256"]=digest(folder/"tokenizer.json")
    r["weight_files_sha256"]={f["path"]:digest(folder/f["path"]) for f in r["weights"]}
    r["weights_sha256"]=next(iter(r["weight_files_sha256"].values())) if len(r["weights"])==1 else hashlib.sha256(dump(r["weight_files_sha256"]).encode()).hexdigest()
    m,t=ettin.load(r,folder)
    assert t.bos_token_id==int(r["bos"])
    return m,t,ettin.projections

def evaluate(model,tok,r,text):
    # Same 64 disjoint 256-target windows as the prior standard; explicit model BOS.
    import numpy as np, torch
    from measure import h
    ids=np.array(tok.encode(text,add_special_tokens=False),dtype="<i8")
    starts=np.linspace(0,len(ids)-257,64,dtype=int)
    assert np.diff(starts).min()>256
    raw=np.stack([ids[i:i+257] for i in starts])
    x=torch.from_numpy(raw.copy()); x[:,0]=int(r["bos"])
    nll=[]; torch.set_num_threads(3)
    try:
        with torch.inference_mode():
            for a in x:
                pred=model(input_ids=a[:-1].unsqueeze(0),use_cache=False).logits[0].float()
                assert pred.shape[0]==256 and pred.shape[1]>=tok.vocab_size
                nll.append(float(torch.nn.functional.cross_entropy(pred,a[1:],reduction="none").double().sum()))
                del pred
    finally: torch.set_num_threads(1)
    loss=math.fsum(nll)/16384
    return dict(loss=loss,ppl=math.exp(loss),nll=nll,targets=16384,labels_sha=h(raw[:,1:]),window_starts=starts.tolist(),target_sha=h(x.numpy()))

def key(r):
    return f"ww_standard/{r['family']}_full/{RUN}/returns/{r['model']}/{r['index']}.zip"

def audit(folder,r):
    import campaign, ladder_inventory, pandas as pd
    rec=json.loads((folder/"record.json").read_text()); ck=rec["checkpoint"]
    assert rec["code"] in ALLOWED and rec["ww_commit"]==WW
    assert all(ck[k]==v for k,v in r.items()),"Checkpoint identity changed"
    assert rec["preflight"]=="passed" and rec["ww_version"]=="0.9.5"
    assert rec["ww_fit_mode"]=="shared_spectrum"
    campaign.check_score(rec["scores"]["test"],256)
    for k in ("weights_sha256","tokenizer_sha256"): assert re.fullmatch("[0-9a-f]{64}",ck[k])
    if r["family"]=="ettin":
        for m in r["weights"]:
            if m["lfs"]: assert ck["weight_files_sha256"][m["path"]]==m["lfs"]
    df=pd.read_parquet(folder/"metrics.parquet")
    n=ladder_inventory.check_inventory(ck,df)
    exp=(6*r["depth"]+2 if r["family"]=="ettin" else 4*r["depth"]+1)
    derived=(2 if r["family"]=="ettin" else 5)*r["depth"]
    assert n==exp,(n,exp,r["model"])
    assert len(df)==rec["rows"]==2*(exp+derived)
    assert set(df.ww_estimator)=={"MLE","Slope-MP"}
    return rec,df
def manifest(folder):
    return "".join(f"{digest(p)}  {p.relative_to(folder)}\n" for p in sorted(folder.rglob("*")) if p.is_file() and p.name!="SHA256SUMS")
def extract(path,folder,r):
    folder.mkdir(exist_ok=True,parents=True)
    with zipfile.ZipFile(path) as z:
        assert sorted(z.namelist())==["SHA256SUMS","environment.txt","metrics.parquet","record.json"]
        for item in z.namelist(): (folder/item).write_bytes(z.read(item))
    assert (folder/"SHA256SUMS").read_text()==manifest(folder)
    return audit(folder,r)
def one(i):
    import campaign,measure,ladder_inventory
    obj=read_plan(); r=obj["rows"][i]
    campaign.matrix_inventory=ladder_inventory.matrix_inventory
    measure.load=load_model; measure.evaluate=evaluate
    root=Path("returns"); root.mkdir(exist_ok=True)
    campaign.worker(dict(r),obj["config"],i,root)
    folder=root/str(i)
    audit(folder,r)
    shutil.copyfile("environment.txt",folder/"environment.txt")
    (folder/"SHA256SUMS").write_text(manifest(folder))
    p=root/f"{i}.zip"
    with zipfile.ZipFile(p,"w",zipfile.ZIP_DEFLATED) as z:
        for f in sorted(folder.iterdir()): z.write(f,f.name)
    publish({key(r):p},f"{r['model']} {r['tag']}")
    shutil.rmtree(folder); p.unlink()
def collect(group,i):
    if i==-1:
        print("All checkpoint returns already present",flush=True); return
    obj=read_plan()
    ids=obj["smoke"][i] if group=="smoke" else obj["shards"][group][i]
    rev,existing=index(); errors=[]
    for idx in ids:
        r=obj["rows"][idx]
        try:
            if key(r) in existing:
                with tempfile.TemporaryDirectory() as t: extract(get(key(r),rev),Path(t),r)
                print("Verified existing return",idx,flush=True); continue
            subprocess.run([sys.executable,str(HERE/"sweep.py"),"one",str(idx)],check=True,timeout=19000)
        except Exception as ex:
            errors.append((idx,str(ex))); print("MISSING_RETURN",idx,ex,flush=True)
    if errors: raise RuntimeError(errors)
if __name__=="__main__":
    cmd=sys.argv[1]
    if cmd=="plan": plan()
    elif cmd=="collect": collect(sys.argv[2],int(sys.argv[3]))
    elif cmd=="one": one(int(sys.argv[2]))
    else: raise ValueError(cmd)
