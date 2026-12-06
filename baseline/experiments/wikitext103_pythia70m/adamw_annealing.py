"""Validation-selected AdamW annealing experiment on the existing WikiText-103 corpus.

No cloud provisioning. Existing campaign is protected by its campaign lock.
All candidates start from the same random seed. Long runs start from scratch,
not from already-annealed short-run checkpoints.
"""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

from tune import prune, analyze_activations, atomic_json

HERE = Path(__file__).resolve().parent
SHORT = [
    ("control", .003, 546, 0.),
    ("short-warmup", .003, 100, 0.),
    ("lr-floor", .003, 546, .1),
    ("short-warmup-floor", .003, 100, .1),
    ("lr001", .001, 100, .1),
    ("lr0006", .0006, 100, .1),
]

def run_candidate(a, label, lr, warm, floor, epochs):
    total = 1820 * epochs
    every = 455
    name = f"adamw-b64-{label}-e{epochs}"
    root = a.work / "runs" / name
    root.mkdir(parents=True, exist_ok=True)
    receipt = root / "complete.json"
    if receipt.exists():
        return json.loads(receipt.read_text())
    cmd = [sys.executable, "-u", str(HERE / "tuned_train.py"), "train",
           "--work", str(a.work), "--device", "tpu", "--microbatch", "32",
           "--arm", "adamw", "--batch", "64", "--run-id", name,
           "--peak-lr", str(lr), "--warmup-steps", str(warm),
           "--min-lr-ratio", str(floor), "--epochs", str(epochs),
           "--schedule-steps", str(total), "--eval-every", str(every),
           "--clip", "1", "--validation-only"]
    print("START", name, total, flush=True)
    def analyze():
        with (root / "spectra.log").open("a") as log:
            subprocess.run([a.ww_python, "-u", str(HERE/"tuned_spectra.py"), str(root)],
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        analyze_activations(root)
        prune(root)
    while True:
        if shutil.disk_usage(a.work).free < 20*1024**3:
            raise RuntimeError("Low persistent disk space")
        checkpoints = sorted(root.glob("step-*.pt"))
        start = int(checkpoints[-1].stem.split("-")[1]) if checkpoints else 0
        if checkpoints:
            analyze()
        if start == total:
            break
        if start > total:
            raise RuntimeError("Unexpected checkpoint beyond schedule")
        end = min(total, start + 4*every)
        with (root / "training.log").open("a") as log:
            ret = subprocess.run(cmd+["--stop-step", str(end)], stdout=log, stderr=subprocess.STDOUT)
        if ret.returncode:
            with (root/"training.log").open("rb") as f:
                f.seek(max(0, (root/"training.log").stat().st_size-12000))
                tail = f.read().decode(errors="replace")
            if "FloatingPointError: Divergent training loss" in tail or "ValueError: Nonfinite TPU gradient" in tail:
                result = dict(name=name,label=label,lr=lr,warmup=warm,floor=floor,epochs=epochs,status="diverged")
                atomic_json(receipt,result)
                print("DIVERGED",name,flush=True)
                return result
            raise RuntimeError(f"Training failed; inspect {root/'training.log'}")
        analyze()
        latest = sorted(root.glob("step-*.pt"))
        if not latest or int(latest[-1].stem.split("-")[1]) != end:
            raise RuntimeError("Missing durable endpoint")
    records = [json.loads(p.read_text())["summary"] for p in sorted((root/"spectral_records").glob("step-*.json"))]
    if not records or any(r["expected"]!=36 or r["valid"]==0 for r in records):
        raise RuntimeError("Missing usable WeightWatcher records")
    if any(not (root/"activation_records"/f"step-{r['step']:08d}.json").is_file() for r in records):
        raise RuntimeError("Missing activation records")
    endpoint = next(r for r in records if r["step"]==total)
    best = min(records,key=lambda r:r["validation_ppl"])
    result = dict(name=name,label=label,lr=lr,warmup=warm,floor=floor,epochs=epochs,status="complete",
                  endpoint=endpoint,best=best)
    atomic_json(receipt,result)
    print("DONE",name,endpoint["validation_ppl"],flush=True)
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,required=True)
    p.add_argument("--existing-work",type=Path,required=True)
    p.add_argument("--ww-python",required=True)
    p.add_argument("--short-only",action="store_true")
    a=p.parse_args()
    if a.work.resolve()==a.existing_work.resolve(): p.error("Use a distinct results directory")
    if not (a.work/"data"/"data.json").is_file(): p.error("Link the verified corpus into work/data")
    if not (a.existing_work/"campaign.lock").is_file(): p.error("Existing campaign lock not found")
    # Refuse to run alongside the existing TPU campaign.
    with (a.existing_work/"campaign.lock").open("a") as old, (a.work/"campaign.lock").open("a") as new:
        try:
            fcntl.flock(old,fcntl.LOCK_EX|fcntl.LOCK_NB)
            fcntl.flock(new,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Another campaign is active; do not launch on the same TPU")
        short=[]
        for recipe in SHORT:
            short.append(run_candidate(a,*recipe,3))
            atomic_json(a.work/"short-ranking.json",sorted(short,key=lambda r:r.get("endpoint",{}).get("validation_ppl",float("inf"))))
        if not a.short_only:
            ranked=sorted((r for r in short if r["status"]=="complete"),key=lambda r:r["endpoint"]["validation_ppl"])
            if not ranked: raise RuntimeError("No successful short runs")
            long=[]
            for r in ranked[:2]:
                long.append(run_candidate(a,r["label"],r["lr"],r["warmup"],r["floor"],10))
                atomic_json(a.work/"long-ranking.json",sorted(long,key=lambda r:r.get("endpoint",{}).get("validation_ppl",float("inf"))))
    print("ADAMW ANNEALING COMPLETE",flush=True)

if __name__=="__main__": main()
