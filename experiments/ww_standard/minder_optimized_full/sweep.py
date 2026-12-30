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
PREFIX=f"ww_standard/minder_optimized_full/{RUN}"
API=HfApi(token=os.environ.get("HF_TOKEN"))
WW="1bdc370e446a772f0c77f62ea8905817bab9ccc9"
CONF=dict(splits=dict(test=dict(dataset="Salesforce/wikitext",revision="b08601e04326c79dfdd32d625aee71d232d685c3",file="wikitext-2-raw-v1/test-00000-of-00001.parquet",column="text")))
SIZES=[(12,286),(16,537),(20,897)]
FAMILY="minder_optimized"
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
def model_plan(depth,nominal,seed):
    repo=f"jkminder/d{depth}_optimized_{nominal}m_seed{seed}"
    main=retry(lambda:API.model_info(repo,files_metadata=True))
    refs=retry(lambda:API.list_repo_refs(repo))
    ref_by_name={r.name:r.target_commit for r in refs.branches+refs.tags}
    specs=[]
    for phase in ("preanneal","annealed"):
        for mark in range(10,201,10):
            tag=f"TPP_{mark}"+("_preanneal" if phase=="preanneal" else "")
            specs.append((phase,mark,tag,ref_by_name.get(tag)))
    # Preserve any extra published TPP checkpoints or initialization.
    known={t[2] for t in specs}
    for tag,sha in sorted(ref_by_name.items()):
        m=re.fullmatch(r"TPP_(\d+)(_preanneal)?",tag)
        if tag not in known and m: specs.append(("preanneal" if m[2] else "annealed",int(m[1]),tag,sha))
        if tag=="from_init": specs.append(("from_init",0,tag,sha))
    specs.sort(key=lambda t:({"from_init":0,"preanneal":1,"annealed":2}[t[0]],t[1]))
    specs.append(("main",200,"main",main.sha))
    def fetch(t):
        phase,mark,tag,sha=t
        row=dict(family=FAMILY,model=repo.split("/")[-1],repo=repo,nominal_M=nominal,depth=depth,seed=seed,tag=tag,phase=phase,step=mark,unit="nominal_TPP",sha=sha or "",main=main.sha,context="256",bos="32759",architecture="nanochat_optimized")
        if not sha:
            row["gap"]="Publisher revision absent"; return row
        info=main if tag=="main" else retry(lambda:API.model_info(repo,revision=sha,files_metadata=True))
        assert info.sha==sha
        w,files=select_files(info)
        tok=next((f for f in files if f["path"]=="tokenizer.json"),None)
        tokrev=sha
        if not tok:
            tok=next((file_meta(x) for x in main.siblings if x.rfilename=="tokenizer.json"),None)
            tokrev=main.sha
        row.update(weights=w,files=files,tokenizer=tok,tokenizer_revision=tokrev)
        if not w: row["gap"]="Publisher revision has no weights"
        elif len(w)!=1 or w[0]["path"]!="model.safetensors": row["gap"]="Unsupported weight file layout (require exact published safetensors)"
        elif not any(f["path"]=="config.json" for f in files) or tok is None: row["gap"]="Missing pinned configuration or tokenizer"
        return row
    with ThreadPoolExecutor(max_workers=6) as pool: rows=list(pool.map(fetch,specs))
    seen={}
    for r in rows:
        if r.get("gap"): continue
        config=next(x for x in r["files"] if x["path"]=="config.json")
        identity=(tuple((x["lfs"] or x["blob"],x["bytes"]) for x in r["weights"]),config["lfs"] or config["blob"],r["tokenizer"]["lfs"] or r["tokenizer"]["blob"])
        assert all(identity)
        # Retain duplicate saves in coverage, but measure each identical source only once.
        if identity in seen: r["alias_of"]=seen[identity]
        else: seen[identity]=r["tag"]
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
    for depth,nominal in SIZES:
        for seed in range(1,9):
            rows.extend(model_plan(depth,nominal,seed))
    for i,r in enumerate(rows): r["index"]=i
    groups=defaultdict(list)
    for r in rows:
        if not r.get("gap") and not r.get("alias_of"): groups[r["model"]].append(r["index"])
    smoke=[]; shards={FAMILY:[]}; seen_sizes=set()
    for model,ids in groups.items():
        row=rows[ids[0]]
        if row["nominal_M"] not in seen_sizes:
            last=next((i for i in reversed(ids) if rows[i]["phase"]=="annealed"),ids[-1])
            smoke.append([last]); ids=[i for i in ids if i!=last]
            seen_sizes.add(row["nominal_M"])
        n={286:9,537:6,897:4}[row["nominal_M"]]
        for j in range(0,len(ids),n): shards[FAMILY].append(ids[j:j+n])
    assert len(smoke)==3, "One or more sizes has no accessible checkpoint"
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
    import model as local_model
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
    m,t=local_model.load(folder,r["depth"],r["nominal_M"])
    assert t.bos_token_id==int(r["bos"])
    return m,t,local_model.projections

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
    return f"{PREFIX}/returns/{r['model']}/{r['index']}.zip"

def audit(folder,r):
    import campaign, inventory, pandas as pd
    rec=json.loads((folder/"record.json").read_text()); ck=rec["checkpoint"]
    assert rec["code"] in ALLOWED and rec["ww_commit"]==WW
    assert all(ck[k]==v for k,v in r.items()),"Checkpoint identity changed"
    assert rec["preflight"]=="passed" and rec["ww_version"]=="0.9.5"
    assert rec["ww_fit_mode"]=="shared_spectrum"
    campaign.check_score(rec["scores"]["test"],256)
    for k in ("weights_sha256","tokenizer_sha256"): assert re.fullmatch("[0-9a-f]{64}",ck[k])
    for m in r["weights"]:
        if m["lfs"]: assert ck["weight_files_sha256"][m["path"]]==m["lfs"]
    df=pd.read_parquet(folder/"metrics.parquet")
    n=inventory.check_inventory(ck,df)
    d=r["depth"]
    exp=7*d+3
    assert n==exp,(n,exp,r["model"])
    assert len(df)==rec["rows"]==2*exp and set(df.ww_scope)=={"native"}
    keys={(m["block"],m["role"]) for m in ck["matrix_inventory"]}
    expected={(i,role) for i in range(d) for role in ("Q","K","V","O","up","down")}
    expected|={(i,role) for i in range(1,d,2) for role in ("value_embedding","value_gate")}
    expected|={(-1,"token_embedding"),(-1,"lm_head"),(-1,"smear_gate")}
    assert keys==expected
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
def matrix_inventory(model,projections):
    import inventory
    result=[]
    for b,role,t,meta in inventory.matrix_inventory(model,projections):
        if role.startswith("other:"):
            name=role[6:]
            m=re.fullmatch(r"model\.value_embeds\.(\d+)\.weight",name)
            if m: b,role=int(m[1]),"value_embedding"
            elif re.fullmatch(r"model\.layers\.\d+\.self_attn\.ve_gate\.weight",name): role="value_gate"
            elif name=="model.smear_gate.weight": b,role=-1,"smear_gate"
            else: raise ValueError("Unexpected native matrix "+name)
        result.append((b,role,t,meta))
    return result

def one(i):
    import campaign,measure,inventory
    obj=read_plan(); r=obj["rows"][i]
    campaign.matrix_inventory=matrix_inventory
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
