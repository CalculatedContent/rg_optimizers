"""Read already measured spectra, verify the score and matrix identities, and print per-role data."""
import hashlib
import io
import json
import os
from pathlib import Path
import zipfile
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from huggingface_hub import hf_hub_download
import run
from audit import _check_record, _check_matrices

SRC = "f995e7d06f2d5323b2c5b165c8ff43cf203fefc7"
REV = "5552fb84612861bad2432c807675a5eed9065991"
DATA = "charlesmartin14/weightwatcher-pretraining-ladders"
PREFIX = "ww_standard/opensci_1p7b/52497095828/raw"
PICO = "ww_standard/pico/52419126881/collection/attempt-1"
PICO_REV = "31923031b690e4b6b02aecd2822b88e7b611f2ca"

def fetch(path,rev):
    return Path(run.retry(lambda:hf_hub_download(repo_id=DATA,repo_type="dataset",filename=path,
                         revision=rev,token=os.getenv("HF_TOKEN") or False))).read_bytes()

def sha(data):
    return hashlib.sha256(data).hexdigest()

def load(item):
    name,pin=item
    path=f"{PREFIX}/{name}/{pin['tag']}.zip"
    data=fetch(path,REV)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        assert sorted(z.namelist())==["SHA256SUMS","environment.txt","metrics.parquet","record.json"]
        manifest=z.read("SHA256SUMS").decode()
        assert manifest=="".join(f"{sha(z.read(p))}  {p}\n" for p in sorted(z.namelist()) if p!="SHA256SUMS")
        rec=json.loads(z.read("record.json"))
        df=pd.read_parquet(io.BytesIO(z.read("metrics.parquet")))
    assert rec["code"]==SRC
    loss,ppl=_check_record(pin,rec)
    flagged=_check_matrices(rec,df)
    part=df.loc[df.ww_estimator.eq("Slope-MP")].sort_values(["ww_role","ww_block"])
    assert len(part)==169
    return name,pin["step"],ppl,flagged,rec["checkpoint"]["tensor_sha256"],sha(data),part

def print_roles():
    jobs=[(name,p) for name,series in run.plans().items() for p in series if p["step"] and 60000<=p["step"]<=72000]
    assert len(jobs)==56
    seen=set()
    with ThreadPoolExecutor(4) as pool:
        for name,step,ppl,flags,tensor,digest,df in pool.map(load,jobs):
            assert tensor not in seen
            seen.add(tensor)
            print("SCORE",name,step,ppl,flags,tensor,digest)
            for role,g in df.groupby("ww_role"):
                assert g.ww_block.tolist()==([-1] if role=="token_embedding" else list(range(24)))
                cols=[(float(v.alpha),int(v.num_pl_spikes)) if v.status=="success" and
                      pd.notna(v.alpha) and v.alpha>1 and 0<v.num_pl_spikes<=v.N else None for v in g.itertuples()]
                print("SPECTRA",name,step,role,int(g.M.iloc[0]),int(g.N.iloc[0]),json.dumps(cols,separators=(",",":")))
    print("AUDITED",len(seen))

def pico():
    checks=fetch(PICO+"/SHA256SUMS",PICO_REV).decode()
    src=fetch(PICO+"/correlations.csv",PICO_REV)
    assert sha(src)+"  correlations.csv" in checks
    d=pd.read_csv(io.BytesIO(src))
    d=d[(d.window=="last_quarter")&(d.method=="shifted_harmonic")&(d.ww_estimator=="Slope-MP")]
    for _,r in d.iterrows():
        print("PICO",r["size"],r.ww_role,r.support,r.steps,r.rho)

if __name__=="__main__":
    print_roles()
    try:
        pico()
    except Exception as e:
        print("Pico optional supplement unavailable",type(e).__name__)
