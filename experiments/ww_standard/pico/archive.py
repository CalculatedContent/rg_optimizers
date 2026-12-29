"""Write one verified bundle per batch. Only the aggregate Markdown is staged by Git."""
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import time
import zipfile
from pathlib import Path

from collect import DIGEST, HERE, OUT, PIN, PROTOCOL, SOURCE, WW, digest, plan, ROLES

REPO = "charlesmartin14/weightwatcher-pretraining-ladders"
RUN = os.environ.get("GITHUB_RUN_ID", "local")
PREFIX = f"ww_standard/pico/{RUN}"
TYPE = dict(repo_id=REPO,repo_type="dataset")


def retry(fn):
    for i in range(6):
        try:
            return fn()
        except Exception:
            if i==5: raise
            time.sleep(3*2**i + os.getpid()%7)


def remote_files(api):
    return {s.rfilename for s in retry(lambda:api.repo_info(**TYPE)).siblings
            if s.rfilename.startswith(PREFIX+"/")}


def read(file, rev="main"):
    from huggingface_hub import hf_hub_download
    return Path(retry(lambda:hf_hub_download(**TYPE, filename=file, revision=rev,
                                              force_download=True,token=os.environ["HF_TOKEN"])))


def publish(folder, target, api):
    expected = {target+"/"+p.name: digest(p) for p in folder.iterdir() if p.is_file()}
    def commit():
        current = api.repo_info(**TYPE)
        previous = {s.rfilename for s in current.siblings if s.rfilename.startswith(target+"/")}
        if previous:
            if previous != expected.keys():
                raise RuntimeError("Inconsistent files under "+target)
            return current.sha
        return api.upload_folder(**TYPE,folder_path=str(folder),path_in_repo=target,
                                 commit_message=f"Archive Pico {RUN} {target.split('/')[-1]}").oid
    revision = retry(commit)
    for path, sha in expected.items():
        if digest(read(path, revision)) != sha:
            raise RuntimeError(f"Archive readback failed at {path}")
    print("HF_VERIFIED",target,revision,len(expected),flush=True)
    return revision


def package(batch,api):
    pins = plan()[batch]
    assert json.loads((OUT/"records.json").read_text())[0]["revision"]==pins[0]["revision"]
    info = dict(ww=WW, protocol=PROTOCOL, commit=os.environ["GITHUB_SHA"],
                source=PIN,manifest_sha256=DIGEST,batch=batch,run=RUN,
                attempt=os.environ["GITHUB_RUN_ATTEMPT"])
    (OUT/"provenance.json").write_text(json.dumps(info,indent=2)+"\n")
    (OUT/"SHA256SUMS").write_text("".join(f"{digest(p)}  {p.name}\n" for p in sorted(OUT.iterdir())
                                        if p.name!="SHA256SUMS" and p.is_file()))
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(Path(tmp)/"bundle.zip","w",zipfile.ZIP_DEFLATED) as z:
            for p in OUT.iterdir():
                if p.is_file():
                    z.write(p,p.name)
        publish(Path(tmp),PREFIX+"/shards/"+batch,api)
    records = json.loads((OUT/"records.json").read_text())
    if any(r["rows"]!=172 or r.get("call_errors",0) for r in records):
        raise RuntimeError("Incomplete measurements saved. Check the coverage report.")


def unpack(path,batch,pins):
    import pandas as pd
    with zipfile.ZipFile(path) as z:
        sums = z.read("SHA256SUMS").decode().splitlines()
        assert {line.split("  ",1)[1] for line in sums} == set(z.namelist())-{"SHA256SUMS"}
        for line in sums:
            h, name = line.split("  ",1)
            assert hashlib.sha256(z.read(name)).hexdigest()==h
        meta = json.loads(z.read("provenance.json"))
        assert (meta["ww"],meta["protocol"],meta["manifest_sha256"],meta["batch"],meta["run"]) == (
            WW,PROTOCOL,DIGEST,batch,RUN)
        records = json.loads(z.read("records.json"))
        assert len(pins)==len(records)
        for pin,record in zip(pins,records):
            assert all(record[k]==v for k,v in pin.items()) and record["rows"] in (0,172)
        expected = {r["revision"] for r in records if r["rows"]}
        if not expected:
            return records,None
        df = pd.read_parquet(io.BytesIO(z.read("metrics.parquet")))
        assert set(df.revision)==expected and len(df)==172*len(expected)
        roles = {(i,role) for i in range(12) for role in ROLES}|{(-1,"embedding"),(-1,"head")}
        keys = {(b,r,e) for b,r in roles for e in ("MLE","Slope-MP")}
        assert df.ww_ref.eq(WW).all() and df.protocol.eq(PROTOCOL).all()
        for pin in pins:
            if pin["revision"] not in expected: continue
            rows = df.loc[df.revision.eq(pin["revision"])]
            assert len(rows)==172 and set(zip(rows.ww_block,rows.ww_role,rows.ww_estimator))==keys
            assert all(rows[k].eq(v).all() for k,v in pin.items())
        return records,df


def report(api):
    import pandas as pd
    from summary import summarize
    current = retry(lambda:api.repo_info(**TYPE))
    names = {s.rfilename for s in current.siblings}
    frames, records, checks = [], [], {}
    for batch,pins in plan().items():
        name = f"{PREFIX}/shards/{batch}/bundle.zip"
        if name not in names:
            records.extend(dict(**r,rows=0,error="missing shard") for r in pins)
            continue
        p = read(name,current.sha)
        rec, df = unpack(p,batch,pins)
        checks[name] = digest(p)
        records.extend(rec)
        if df is not None:
            frames.append(df)
    if not frames:
        raise RuntimeError("No verified returns")
    df = pd.concat(frames,ignore_index=True)
    folder = Path("collection")
    folder.mkdir()
    shutil.copyfile(SOURCE,folder/"checkpoints.csv")
    df.to_parquet(folder/"metrics.parquet",compression="zstd",index=False)
    (folder/"records.jsonl").write_text("".join(json.dumps(r)+"\n" for r in records))
    (folder/"bundles.json").write_text(json.dumps(dict(source=PIN,ww=WW,protocol=PROTOCOL,
        code=os.environ["GITHUB_SHA"],shard_revision=current.sha,sha256=checks),indent=2)+"\n")
    run_url = f"https://github.com/CalculatedContent/rg_optimizers/actions/runs/{RUN}"
    target = PREFIX+"/collection/attempt-"+os.environ["GITHUB_RUN_ATTEMPT"]
    url = f"https://huggingface.co/datasets/{REPO}/tree/main/{target}"
    report = summarize(df,folder,url,run_url)
    complete = len(df)==65704 and not df.call_failure.any()
    report += (f"\n**{'Complete inventory' if complete else 'Partial return'}** · {len(df):,} of 65,704 "
               f"matrix–estimator records, {int(df.call_failure.sum())} call-error rows and "
               f"{int(df.status.ne('success').sum())} total non-success rows.\n")
    (folder/"README.md").write_text(report)
    (folder/"SHA256SUMS").write_text("".join(f"{digest(p)}  {p.name}\n" for p in sorted(folder.iterdir())
                                            if p.name!="SHA256SUMS"))
    rev = publish(folder,target,api)
    published = report.replace("/tree/main/",f"/tree/{rev}/")
    (HERE/"RESULTS.md").write_text(published)
    with open(os.environ["GITHUB_STEP_SUMMARY"],"a") as f:
        f.write(published)
    print("SUMMARY",len(df),"records",len(checks),"verified bundles",flush=True)
    if not complete:
        raise RuntimeError("Partial return. Missing coverage is marked.")


if __name__=="__main__":
    from huggingface_hub import HfApi
    token = os.environ["HF_TOKEN"]
    assert token and RUN.isdigit()
    api = HfApi(token=token)
    key=sys.argv[2] if len(sys.argv)>2 else None
    if sys.argv[1]=="upload":
        package(key,api)
    elif sys.argv[1]=="report":
        report(api)
    elif sys.argv[1]=="check":
        pins=plan()[key]
        file=PREFIX+"/shards/"+key+"/bundle.zip"
        done=file in remote_files(api)
        if done:
            rec,df=unpack(read(file),key,pins)
            assert df is not None and len(df)==len(pins)*172 and not df.call_failure.any()
        with open(os.environ["GITHUB_OUTPUT"],"a") as out:
            print("done="+str(done).lower(),file=out)
    else: raise ValueError("Unexpected archive task")
