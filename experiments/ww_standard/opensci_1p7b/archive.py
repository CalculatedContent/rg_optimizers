"""Keep only audited measurements on the ladder dataset. Never store source weights."""
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from huggingface_hub import HfApi, hf_hub_download
import run

DATASET="charlesmartin14/weightwatcher-pretraining-ladders"
TYPE=dict(repo_id=DATASET,repo_type="dataset")
RUN=os.environ["GITHUB_RUN_ID"]
COMMIT=os.environ["GITHUB_SHA"]
PREFIX=f"ww_standard/opensci_1p7b/{RUN}"
API=HfApi(token=os.environ["HF_TOKEN"])
PLANS=run.plans()

def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def manifest(folder):
    return "".join(f"{digest(p)}  {p.relative_to(folder)}\n" for p in sorted(folder.rglob("*"))
                   if p.is_file() and p!=folder/"SHA256SUMS")

def retry(fn):
    for i in range(7):
        try:
            return fn()
        except Exception as exc:
            code=getattr(getattr(exc,"response",None),"status_code",None)
            if i==6 or isinstance(exc,(AssertionError,ValueError)) or code in (401,403):
                raise
            time.sleep(min(180,6*2**i)+random.uniform(1,9))

def index():
    info=retry(lambda:API.repo_info(**TYPE))
    return info.sha,{x.rfilename for x in info.siblings if x.rfilename.startswith(PREFIX+"/")}

def get(path,rev):
    return Path(retry(lambda:hf_hub_download(**TYPE,filename=path,revision=rev,token=os.environ["HF_TOKEN"],
                                             force_download=True)))

def publish(files,description):
    # Every writer owns disjoint keys. Check again after ambiguous HTTP responses.
    def save():
        rev,names=index()
        if names.intersection(files):
            assert set(files)<=names,"Overlapping or partial output. Stop before writing."
            return rev
        from huggingface_hub import CommitOperationAdd
        additions=[CommitOperationAdd(path_in_repo=key,path_or_fileobj=str(p)) for key,p in files.items()]
        return API.create_commit(**TYPE,operations=additions,commit_message=f"Open-Sci 1.7B {RUN} {description}",
                                 parent_commit=rev).oid
    rev=retry(save)
    for key,path in files.items():
        assert digest(get(key,rev))==digest(path),key
    print("HF_VERIFIED",description,rev,len(files),flush=True)
    return rev

def key(name,i):
    return f"{PREFIX}/raw/{name}/{PLANS[name][i]['tag']}.zip"

def bundle(folder,dest):
    (folder/"SHA256SUMS").write_text(manifest(folder))
    with zipfile.ZipFile(dest,"w",zipfile.ZIP_DEFLATED) as z:
        for p in sorted(folder.rglob("*")):
            if p.is_file():
                z.write(p,str(p.relative_to(folder)))

def recover(name,i,revision):
    folder=run.OUT/name/str(i)
    path=get(key(name,i),revision)
    with zipfile.ZipFile(path) as z:
        assert sorted(z.namelist())==["SHA256SUMS","environment.txt","metrics.parquet","record.json"]
        folder.mkdir(parents=True,exist_ok=False)
        for item in z.namelist():
            (folder/item).write_bytes(z.read(item))
    assert (folder/"SHA256SUMS").read_text()==manifest(folder)
    rec=run.audit_one(name,i)
    assert rec["code"]==COMMIT
    print("RESTORED",name,i,rec["rows"],flush=True)
    return path

def collect(shard):
    items=run.shards()[shard]
    rev,existing=index()
    failed=[]
    for name,i in items:
        remote=key(name,i)
        if remote in existing:
            recover(name,i,rev)
            continue
        env=dict(os.environ)
        env.pop("HF_TOKEN",None)
        status=subprocess.run([sys.executable,str(run.HERE/"run.py"),"one",name,str(i)],env=env)
        if status.returncode:
            failed.append((name,i))
            continue
        run.audit_one(name,i)
        folder=run.OUT/name/str(i)
        shutil.copyfile("environment.txt",folder/"environment.txt")
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"checkpoint.zip"
            bundle(folder,p)
            publish({remote:p},f"{name} {PLANS[name][i]['tag']}")
    if failed:
        raise RuntimeError(f"Missing measurements {failed}. Verified returns stay archived.")

def finish():
    import report
    root=Path("release")
    root.mkdir(exist_ok=True)
    rev,names=index()
    weights={}
    expected={key(n,i) for n,pins in PLANS.items() for i in range(len(pins))}
    assert {p for p in names if p.startswith(PREFIX+"/raw/")}==expected,"Incomplete or extra checkpoint bundles"
    for n,pins in PLANS.items():
        for i in range(len(pins)):
            weights[key(n,i)]=digest(recover(n,i,rev))
    report.report()
    results=root/"results"
    assert len(list(results.glob("*/overview.jpg")))==8
    import pandas as pd
    assert pd.read_csv(results/"gaps.csv").empty
    assert len(pd.read_csv(results/"scores.csv"))==296
    collection=PREFIX+"/collection"
    saved={p for p in names if p.startswith(collection+"/")}
    if saved:
        # Re-use the already verified result bytes on a publication-only retry.
        assert saved=={collection+"/results.zip",collection+"/SHA256SUMS"}
        z=get(collection+"/results.zip",rev)
        assert get(collection+"/SHA256SUMS",rev).read_text()==digest(z)+"  results.zip\n"
        with zipfile.ZipFile(z) as f:
            assert f.read("plan.json") == run.RAW
            assert json.loads(f.read("raw.json"))["sha256"]==weights
            assert all(not Path(p).is_absolute() and ".." not in Path(p).parts for p in f.namelist())
            shutil.rmtree(root)
            f.extractall(root)
        assert (root/"SHA256SUMS").read_text()==manifest(root)
    else:
        (root/"plan.json").write_bytes(run.RAW)
        (root/"raw.json").write_text(json.dumps(dict(run=RUN,code=COMMIT,revision=rev,sha256=weights),indent=2)+"\n")
        (results/"SHA256SUMS").write_text(manifest(results))
        z=Path("results.zip")
        bundle(root,z)
        checks=Path("SHA256SUMS")
        checks.write_text(digest(z)+"  results.zip\n")
        rev=publish({collection+"/results.zip":z,collection+"/SHA256SUMS":checks},"verified collection")
    assert (results/"SHA256SUMS").read_text()==manifest(results)
    proof=dict(repository=DATASET,revision=rev,path=collection,sha256=digest(z),measurements=len(weights),
               url=f"https://huggingface.co/datasets/{DATASET}/tree/{rev}/{collection}")
    (run.HERE/"huggingface.json").write_text(json.dumps(proof,indent=2)+"\n")
    shutil.copytree(results,run.HERE/"results")
    print("COLLECTION",proof,flush=True)

if __name__=="__main__":
    if sys.argv[1]=="collect":
        collect(int(sys.argv[2]))
    elif sys.argv[1]=="finish":
        finish()
    else:
        raise ValueError("Unknown task")
