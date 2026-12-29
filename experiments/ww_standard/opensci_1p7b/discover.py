"""Pin the publisher's 300B-token, 4096-context v0.01 1.7B series. No weights or code downloaded."""
import json, os, random, re, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

HERE = Path(__file__).resolve().parent
LABELS = {"c4": "C4", "commoncorpus": "CommonCorpus", "dclm": "DCLM", "fineweb-edu-1.4t": "FineWeb-Edu",
          "hplt-2.0": "HPLT 2.0", "nemotron-hq": "Nemotron-CC-HQ", "pile": "Pile", "slimpajama": "SlimPajama"}
TAGS = [f"iter_{n:07d}" for n in range(2000, 72001, 2000)] + ["main"]
def repo_for(key):
    return "open-sci/open-sci-ref-v0.01-1.7b-" + key + "-300B-4096" + ("-warmup25000" if key == "c4" else "")

def query(repo, suffix):
    token = os.environ.get("HF_TOKEN")
    headers = {"Authorization": "Bearer " + token} if token else {}
    for trial in range(7):
        try:
            with urlopen(Request(f"https://huggingface.co/api/models/{repo}/{suffix}",headers=headers),timeout=65) as f:
                return json.load(f)
        except (HTTPError, URLError, TimeoutError, ConnectionError) as exc:
            status = getattr(exc, "code", None)
            if (status and status not in (429,408) and status < 500) or trial==6:
                raise
            retry = getattr(exc,"headers",{}).get("Retry-After","")
            wait = int(retry) if retry.isdigit() else 0
            time.sleep(max(wait, 8*2**trial) + 3*random.random())

def pin(repo,tag,sha):
    assert re.fullmatch("[a-f0-9]{40}",sha)
    meta=query(repo,"revision/"+sha+"?blobs=true")
    assert meta["sha"]==sha
    files={x["rfilename"]:x for x in meta["siblings"]}
    if "model.safetensors" not in files:
        return dict(tag=tag,sha=sha,reason="No model.safetensors",files=sorted(files))
    w=files["model.safetensors"]
    cfg=files["config.json"]["blobId"]
    digest=w["lfs"]["sha256"]
    assert re.fullmatch("[a-f0-9]{64}",digest) and re.fullmatch("[a-f0-9]{40}",cfg)
    assert 3_420_000_000 < w["size"] < 3_450_000_000, (repo,tag,w["size"])
    tokenizer=files.get("tokenizer.json",{}).get("blobId")
    return dict(tag=tag,sha=sha,expected_lfs=digest,config_blob=cfg,tokenizer_blob=tokenizer,weight_bytes=w["size"])

def build():
    base=json.loads((HERE.parent/"opensci_1p3b/plan.json").read_text())
    plan=dict(inventory_run=os.environ["GITHUB_RUN_ID"],tokenizer_blob=base["tokenizer_blob"],
              splits=base["splits"],series={})
    hashes=set()
    for key,label in LABELS.items():
        repo=repo_for(key)
        refs=query(repo,"refs")
        by_name={ref["name"]:ref["targetCommit"] for kind in ("tags","branches") for ref in refs[kind]}
        print("REFS",repo,len(by_name),sorted(set(by_name)-set(TAGS)),flush=True)
        assert "main" in by_name and not any(t.startswith("iter_") and t not in TAGS for t in by_name)
        with ThreadPoolExecutor(3) as pool:
            items=list(pool.map(lambda t: pin(repo,t,by_name[t]) if t in by_name else dict(tag=t,reason="No tag"),TAGS))
        rows=[]; missing=[]
        for v in items:
            if v.get("reason"):
                missing.append(v)
            elif v["expected_lfs"] in hashes:
                missing.append(dict(v,reason="Repeated weight digest"))
            else:
                rows.append(v)
                hashes.add(v["expected_lfs"])
        print("PINNED",key,len(rows),"GAPS",missing,flush=True)
        assert rows and rows[-1]["tag"]=="main" and rows[-1]["tokenizer_blob"]==plan["tokenizer_blob"]
        assert all(r["tokenizer_blob"] in (None,plan["tokenizer_blob"]) for r in rows)
        plan["series"][key.replace(".","_")]=dict(label=label,repo=repo,corpus=key,warmup=25000,
                                                 release_step=72661,rows=rows,unavailable=missing)
    plan["total"]=len(hashes)
    return plan

if __name__=="__main__":
    plan=build()
    print("TOTAL",plan["total"])
    (HERE/"plan.json").write_text(json.dumps(plan,indent=2)+"\n")
