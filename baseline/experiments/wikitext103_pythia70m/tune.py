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

def run(a):
    if shutil.disk_usage(a.work).free < 30*1024**3:
        raise RuntimeError("Insufficient persistent disk space")
    arms=("adamw","sgdm") if a.arm=="both" else (a.arm,)
    subprocess.run([sys.executable,str(HERE/"check_sgdm.py"),"--tpu"],check=True)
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
    if a.stage!="screen":
        previous="screen" if a.stage=="promote" else "promote"
        selected=[]
        for arm in arms:
            ranked=sorted((c for c in candidates if c["arm"]==arm and score(c,previous)<float("inf")),key=lambda c:score(c,previous))
            if not ranked: raise RuntimeError(f"No finished {previous} candidates for {arm}")
            selected.extend(ranked[:3 if a.stage=="promote" else 1])
        candidates=selected
    results=[]
    for c in candidates:
        b=c["batch"]; name=c["name"]; root=a.work/"runs"/name
        root.mkdir(parents=True,exist_ok=True)
        end=64000//b if a.stage=="screen" else 320000//b if a.stage=="promote" else c["total"]
        # 8.192M tokens between measurements across batch sizes.
        every=8000//b
        every=max(1,every)
        cmd=[sys.executable,"-u",str(HERE/"tuned_train.py"),"train","--work",str(a.work),"--device","tpu","--microbatch","32","--arm",c["arm"],"--batch",str(b),"--run-id",name,"--peak-lr",str(c["lr"]),"--momentum",str(c["momentum"]),"--clip",str(c["clip"]),"--schedule-steps",str(c["total"]),"--stop-step",str(end),"--warmup-steps",str(max(1,6400//b)),"--min-lr-ratio",".1","--eval-every",str(every),"--validation-only"]
        print("START",name,a.stage,end,flush=True)
        if shutil.disk_usage(a.work).free < 20*1024**3:
            raise RuntimeError("Low disk space; no further training")
        with (root/"training.log").open("a") as log:
            ret=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
        if ret.returncode:
            # Do not classify infrastructure errors as bad hyperparameters.
            tail=(root/"training.log").read_text()[-12000:]
            if "FloatingPointError: Divergent training loss" not in tail and "ValueError: Nonfinite TPU gradient" not in tail:
                raise RuntimeError(f"Training failed: {root}/training.log")
            print("DIVERGED",name,flush=True)
            continue
        with (root/"spectra.log").open("a") as log:
            subprocess.run([a.ww_python,"-u",str(HERE/"spectra.py"),str(root),"--native-tpu"],stdout=log,stderr=subprocess.STDOUT,check=True)
        with (root/"trajectory.csv").open() as f:
            rows=list(csv.DictReader(f))
        if any(int(r["valid"])!=36 or int(r["expected"])!=36 for r in rows):
            raise RuntimeError(f"Incomplete WeightWatcher fits: {name}")
        results.append(dict(**c,stage=a.stage,step=end,validation_ppl=score(c,a.stage)))
        tmp=a.work/f"{a.stage}-ranking.tmp"
        tmp.write_text(json.dumps(sorted(results,key=lambda r:(r["arm"],r["validation_ppl"])),indent=2))
        tmp.replace(a.work/f"{a.stage}-ranking.json")
        print("DONE",name,score(c,a.stage),flush=True)

if __name__=="__main__": main()
