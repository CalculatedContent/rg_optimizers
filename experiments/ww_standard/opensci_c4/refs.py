"""Inspect public, data-only Open-Sci revisions. This script never loads a model."""
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen
from urllib.parse import quote
from pathlib import Path
import time, json, re

REPO = "open-sci/open-sci-ref-v0.01-0.13b-c4-300B-4096-warmup25000-lr0.006-2"
BASE = "https://huggingface.co/api/models/" + REPO

def read(path):
    for i in range(4):
        try:
            with urlopen(Request(BASE + path, headers={"User-Agent":"OpenSciRefInventory/1.0"}), timeout=35) as resp:
                return json.load(resp)
        except Exception:
            if i == 3:
                raise
            time.sleep(2**i)

def inspect(ref):
    sha, names = ref
    assert re.fullmatch("[0-9a-f]{40}",sha)
    obj = read("/revision/" + sha + "?blobs=true")
    assert obj["sha"] == sha
    files = {v["rfilename"]: v for v in obj["siblings"]}
    w = files.get("model.safetensors", {})
    result = dict(names=names, sha=sha, weights=w.get("lfs", {}).get("sha256"), size=w.get("size"),
                  config=files.get("config.json", {}).get("blobId"), tokenizer=files.get("tokenizer.json", {}).get("blobId"))
    print("PIN", json.dumps(result),flush=True)
    return result

if __name__ == "__main__":
    groups = {}
    refs = read("/refs")
    for category in ["tags","branches"]:
        for item in refs.get(category, []):
            groups.setdefault(item["targetCommit"], []).append(item["name"])
    history = read("/commits/main")
    for x in history:
        print("HISTORY", x["id"], json.dumps(str(x.get("title",""))[:140]))
        if re.search("iter|checkpoint|step|final", x.get("title",""), re.I):
            groups.setdefault(x["id"], []).append("history:" + x["title"][:100])
    print("REF COUNT", len(groups), flush=True)
    assert 1 <= len(groups) <= 150
    with ThreadPoolExecutor(3) as pool:
        results = list(pool.map(inspect, groups.items()))
    Path("ref-inventory.json").write_text(json.dumps(dict(repo=REPO, refs=refs, history=history, metadata=results), indent=2)+"\n")
    print("DISTINCT", len(set(r["weights"] for r in results if r["weights"])),flush=True)
