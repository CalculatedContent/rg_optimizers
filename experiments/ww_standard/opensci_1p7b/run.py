"""Open-Sci 1.7B. Only fetch the three data files in each immutable manifest row."""
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
import time
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from discover import LABELS as CORPORA, TAGS, repo_for
from opensci_c4_series import TOKENIZER, TARGET, LABELS
import campaign as c

OUT = Path("out")
PIN = "c9381337f5416ba02e4d2a6e74026a0a425e886102d0d91ff907abd040edf27f"
RAW = (HERE/"plan.json").read_bytes()
PLAN = json.loads(RAW)

def plans():
    assert hashlib.sha256(RAW).hexdigest() == PIN
    assert c.SVD_METHOD=="fast" and c.WW=="1bdc370e446a772f0c77f62ea8905817bab9ccc9"
    c.test_source(PLAN)
    grouped = {}
    for corpus,label in CORPORA.items():
        name=corpus.replace(".","_")
        source=PLAN["series"][name]
        assert source["repo"]==repo_for(corpus) and source["label"]==label
        assert not source["unavailable"] and source["release_step"]==72661
        assert [v["tag"] for v in source["rows"]]==TAGS
        rows=[]
        for v in source["rows"]:
            tag=v["tag"]
            assert re.fullmatch("[a-f0-9]{40}",v["sha"]) and re.fullmatch("[a-f0-9]{64}",v["expected_lfs"])
            assert re.fullmatch("[a-f0-9]{40}",v["config_blob"])
            assert v["weight_bytes"]==3428804400 and v["tokenizer_blob"]==PLAN["tokenizer_blob"]
            step=None if tag=="main" else int(tag[5:])
            rows.append(dict(**v,family="Open-Sci",model="open-sci-1p7b-"+name,dataset=label,
                             nominal_M="1700",group="pretraining",repo=source["repo"],
                             main=source["rows"][-1]["sha"],revision=v["sha"],step=step,
                             unit="release" if step is None else "step",available="36",
                             subdir="",raw="",token_repo="",token_sha="",token_dir="",
                             bos="",bosspec="",context="256"))
        grouped[name]=rows
    assert len(grouped)==8 and sum(map(len,grouped.values()))==PLAN["total"]==296
    for field in ("sha","expected_lfs"):
        assert len({v[field] for rows in grouped.values() for v in rows})==PLAN["total"]
    return grouped

def shards():
    groups=plans()
    # C4 release is a real measurement, exclusively the first job.
    batches=[[(key,36)] for key in groups]
    for step in range(35,-1,-3):
        batches.extend([[(key,i) for i in range(step,step-3,-1)] for key in groups])
    assert sorted(sum(batches,[]))==sorted((n,i) for n,g in groups.items() for i in range(len(g)))
    assert len(batches)==104 and batches[0]==[("c4",36)]
    return batches

def retry(func):
    import requests
    for i in range(6):
        try:
            return func()
        except (requests.RequestException,OSError) as exc:
            resp=getattr(exc,"response",None)
            status=getattr(resp,"status_code",None)
            if i==5 or status in (400,401,403,404,422):
                raise
            headers=getattr(resp,"headers",{})
            delay=headers.get("Retry-After","")
            secs=max(int(delay) if delay.isdigit() else 0,10*2**i)+random.uniform(1,9)
            print("Retry transfer",status,round(secs),flush=True)
            time.sleep(secs)

def blob(data):
    return hashlib.sha1(b"blob %d\0" % len(data)+data).hexdigest()

def checked_load(row,tmp):
    import adapter1700
    import measure
    from huggingface_hub import hf_hub_download
    from transformers import PreTrainedTokenizerFast
    folder=tmp/"weights"
    def get(filename):
        return Path(retry(lambda: hf_hub_download(row["repo"],filename=filename,
                            revision=row["sha"],local_dir=folder,token=False)))
    cfg=get("config.json").read_bytes()
    assert blob(cfg)==row["config_blob"]
    row["architecture"]="opensci"
    row["config_sha256"]=hashlib.sha256(cfg).hexdigest()
    suffix=json.loads(cfg).get("_name_or_path","").rstrip("/").split("/")[-1]
    row["publisher_iteration"]=suffix
    assert suffix==("iter_0072661" if row["tag"]=="main" else row["tag"]), (suffix,row["tag"])
    tk=get("tokenizer.json")
    row["tokenizer_sha256"]=measure.digest(tk)
    assert blob(tk.read_bytes())==row["tokenizer_blob"] and row["tokenizer_sha256"]==TOKENIZER
    tok=PreTrainedTokenizerFast(tokenizer_file=str(tk))
    row["tok_source"]=row["repo"]+"@"+row["sha"]+":"
    weights=get("model.safetensors")
    assert weights.stat().st_size==row["weight_bytes"]
    row["weights_sha256"]=measure.digest(weights)
    assert row["weights_sha256"]==row["expected_lfs"]
    model=adapter1700.load(folder)
    row["parameter_count"]=sum(p.numel() for p in model.parameters())
    assert model.source_bf16 and row["parameter_count"]==1714377728
    h=hashlib.sha256()
    for key,t in sorted(model.state_dict().items()):
        h.update(json.dumps([key,list(t.shape),str(t.dtype)]).encode())
        h.update(memoryview(t.detach().cpu().contiguous().numpy()).cast("B"))
    row["tensor_sha256"]=h.hexdigest()
    return model,tok,adapter1700.projections

def audit_one(name,i,root=OUT):
    import pandas as pd
    from audit import _check_record,_check_matrices
    folder=root/name/str(i)
    rec=json.loads((folder/"record.json").read_text())
    pin=plans()[name][i]
    _check_record(pin,rec)
    _check_matrices(rec,pd.read_parquet(folder/"metrics.parquet"))
    return rec

def measure_one(name,i):
    import measure
    import torch
    from audit import STARTS
    torch.set_num_threads(1)
    pin=plans()[name][i]
    score,analyze=c.score_split,c.analyze_matrices
    def checked_score(*args):
        s=retry(lambda:score(*args))
        assert s["target_sha"]==TARGET and s["labels_sha"]==LABELS and s["window_starts"]==STARTS
        return s
    def after_score(row,model,projections,out,issues):
        # Restore the original BF16 values after FP32 inference.
        return analyze(row,model.bfloat16(),projections,out,issues)
    with (patch.object(measure,"load",checked_load),
          patch.object(c,"score_split",checked_score),
          patch.object(c,"analyze_matrices",after_score)):
        c.worker(dict(pin),PLAN,i,OUT/name)
    rec=audit_one(name,i)
    print("AUDITED",name,pin["tag"],rec["rows"],rec["scores"]["test"]["ppl"],flush=True)

if __name__=="__main__":
    if sys.argv[1]=="plan":
        batches=shards()
        print("Validated",len(batches),"shards and",PLAN["total"],"distinct saves")
        if "GITHUB_OUTPUT" in os.environ:
            with open(os.environ["GITHUB_OUTPUT"],"a") as f:
                print("remaining="+json.dumps(list(range(1,len(batches)))),file=f)
    elif sys.argv[1]=="one":
        measure_one(sys.argv[2],int(sys.argv[3]))
    else:
        raise ValueError("Unknown command")
