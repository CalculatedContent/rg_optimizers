"""Staged, validation-selected baseline search; no resource provisioning.
Each trial runs on all eight TPU chips, sequentially. Original pilot untouched.
"""
import argparse
import csv
import fcntl
import itertools
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import math

HERE=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--work",type=Path,required=True)
    p.add_argument("--ww-python",required=True)
    p.add_argument("--arm",choices=("adamw","sgdm","both"),default="both")
    p.add_argument("--stage",choices=("screen","promote","final"),default="screen")
    a=p.parse_args()
    a.work.mkdir(parents=True,exist_ok=True)
    with (a.work/"campaign.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(a)

def atomic_json(path,value):
    tmp=path.with_suffix(".tmp"); tmp.write_text(json.dumps(value,indent=2)); tmp.replace(path)

def analyze_activations(root):
    with (root/"activations.log").open("a") as log:
        subprocess.run([sys.executable,"-u",str(HERE/"offline_activations.py"),str(root)],stdout=log,stderr=subprocess.STDOUT,check=True)

def prune(root):
    paths=sorted(root.glob("step-*.pt"))
    if not paths: return
    records=[json.loads(f.read_text())["summary"] for f in (root/"spectral_records").glob("step-*.json")]
    best=min(records,key=lambda r:r["validation_ppl"])["step"] if records else None
    keep={paths[-1].name,f"step-{best:08d}.pt" if best is not None else ""}
    for path in paths:
        if path.name not in keep and (root/"spectral_records"/(path.stem+".json")).is_file() and (root/"activation_records"/(path.stem+".json")).is_file(): path.unlink()

def run(a):
    if shutil.disk_usage(a.work).free < 30*1024**3:
        raise RuntimeError("Insufficient persistent disk space")
    arms=("adamw","sgdm") if a.arm=="both" else (a.arm,)
    subprocess.run([sys.executable,str(HERE/"check_sgdm.py"),"--tpu"],check=True)
    if not (a.work/"data"/"data.json").is_file(): raise RuntimeError("Link the original verified corpus into work/data first")
    candidates=[]
    for arm in arms:
        if arm=="adamw":
            grid=[(64,lr,.9,1.) for lr in (.0003,.0006,.001,.003,.006)]
            grid += [(b,lr,.9,1.) for b in (32,128,256) for lr in (.0006,.003)]
        else:
            grid=[(64,lr,.9,1.) for lr in (.01,.03,.1,.3,1.)]
            grid += [(64,lr,m,c) for lr,m,c in itertools.product((.03,.1,.3),(.9,.95,.98),(2.,))]
            grid += [(64,.03,.99,2.),(64,.1,.95,5.),(64,.3,.9,5.)]
            grid += [(b,lr,.9,2.) for b in (32,128,256) for lr in (.1,.3)]
        for b,lr,m,c in grid:
            name=f"{arm}-b{b}-lr{lr:g}-m{m:g}-c{c:g}"
            # Compare identical token exposures at each stage. Same schedule
            # persists on promotion; no restart or learning-rate reset.
            scale=64//b if b<=64 else None
            total=5824000//b # 50 epochs on original common prefix
            candidates.append(dict(arm=arm,batch=b,lr=lr,momentum=m,clip=c,name=name,total=total))
    def score(c,stage):
        step=64000//c["batch"] if stage=="screen" else 320000//c["batch"] if stage=="promote" else c["total"]
        f=a.work/"runs"/c["name"]/f"metrics-{step:08d}.json"
        return json.loads(f.read_text())["validation_ppl"] if f.exists() else float("inf")
    def receipt(c,stage):
        return a.work/"runs"/c["name"]/(stage+".json")
    if a.stage!="screen":
        previous="screen" if a.stage=="promote" else "promote"
        selected=[]
        for arm in arms:
            pool=[c for c in candidates if c["arm"]==arm]
            if previous=="screen" and any(not receipt(c,previous).is_file() for c in pool):
                raise RuntimeError(f"Finish the full screening grid for {arm} before promotion")
            if previous=="promote":
                screen=sorted((c for c in pool if receipt(c,"screen").is_file() and json.loads(receipt(c,"screen").read_text())["status"]=="complete"),key=lambda c:score(c,"screen"))[:3]
                if any(not receipt(c,previous).is_file() for c in screen): raise RuntimeError(f"Finish all promoted trials for {arm}")
            ranked=sorted((c for c in pool if receipt(c,previous).is_file() and json.loads(receipt(c,previous).read_text())["status"]=="complete"),key=lambda c:score(c,previous))
            if not ranked: raise RuntimeError(f"No finished {previous} candidates for {arm}")
            selected.extend(ranked[:3 if a.stage=="promote" else 1])
        candidates=selected
    results=[]
    for c in candidates:
        b=c["batch"]; name=c["name"]; root=a.work/"runs"/name
        root.mkdir(parents=True,exist_ok=True)
        end=64000//b if a.stage=="screen" else 320000//b if a.stage=="promote" else c["total"]
        # 8,388,608 tokens between measurements across batch sizes.
        every=8192//b
        every=max(1,every)
        cmd=[sys.executable,"-u",str(HERE/"tuned_train.py"),"train","--work",str(a.work),"--device","tpu","--microbatch","32","--arm",c["arm"],"--batch",str(b),"--run-id",name,"--peak-lr",str(c["lr"]),"--momentum",str(c["momentum"]),"--clip",str(c["clip"]),"--schedule-steps",str(c["total"]),"--stop-step",str(end),"--warmup-steps",str(max(1,6400//b)),"--min-lr-ratio",".1","--eval-every",str(every),"--validation-only"]
        marker=receipt(c,a.stage)
        if marker.exists():
            status=json.loads(marker.read_text())
            if status["status"]=="complete": results.append(status["result"])
            continue
        print("START",name,a.stage,end,flush=True)
        if shutil.disk_usage(a.work).free < 20*1024**3:
            raise RuntimeError("Low disk space; no further training")
        latest=sorted(root.glob("step-*.pt"))
        start=int(latest[-1].stem.split("-")[1]) if latest else 0
        if start>end: raise RuntimeError("Run already exceeds stage; inspect receipt")
        ret=None
        # Break long runs into bounded chunks, analyze then retain best/latest.
        # This limits disk consumption and allows exact checkpoint continuation.
        while start<end or not latest:
            chunk_end=min(end,start+every*4)
            chunk_cmd=list(cmd)
            chunk_cmd[chunk_cmd.index("--stop-step")+1]=str(chunk_end)
            with (root/"training.log").open("a") as log:
                ret=subprocess.run(chunk_cmd,stdout=log,stderr=subprocess.STDOUT)
            if ret.returncode: break
            with (root/"spectra.log").open("a") as log:
                subprocess.run([a.ww_python,"-u",str(HERE/"tuned_spectra.py"),str(root)],stdout=log,stderr=subprocess.STDOUT,check=True)
            analyze_activations(root)
            prune(root)
            start=chunk_end
            latest=sorted(root.glob("step-*.pt"))
            if not latest or int(latest[-1].stem.split("-")[1])!=start: raise RuntimeError("Missing durable chunk endpoint")
        if ret is not None and ret.returncode:
            # Do not classify infrastructure errors as bad hyperparameters.
            tail=(root/"training.log").read_text()[-12000:]
            if "FloatingPointError: Divergent training loss" not in tail and "ValueError: Nonfinite TPU gradient" not in tail:
                raise RuntimeError(f"Training failed: {root}/training.log")
            atomic_json(marker,dict(status="diverged"))
            print("DIVERGED",name,flush=True)
            continue
        with (root/"spectra.log").open("a") as log:
            subprocess.run([a.ww_python,"-u",str(HERE/"tuned_spectra.py"),str(root)],stdout=log,stderr=subprocess.STDOUT,check=True)
        analyze_activations(root)
        with (root/"trajectory.csv").open() as f:
            rows=list(csv.DictReader(f))
        if any(int(r["valid"])==0 or int(r["expected"])!=36 for r in rows):
            raise RuntimeError(f"Incomplete WeightWatcher fits: {name}")
        result=dict(**c,stage=a.stage,step=end,validation_ppl=score(c,a.stage))
        if not math.isfinite(result["validation_ppl"]): raise RuntimeError("Missing endpoint metrics")
        atomic_json(marker,dict(status="complete",result=result))
        results.append(result)
        prune(root)
        atomic_json(a.work/f"{a.stage}-ranking.json",sorted(results,key=lambda r:(r["arm"],r["validation_ppl"])))
        print("DONE",name,score(c,a.stage),flush=True)

if __name__=="__main__": main()
