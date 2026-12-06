"""Single Pythia-70M AdamW reproduction attempt of Sieber et al. (NeurIPS 2024).

Table 1 target: training PPL 13.15. Appendix J.3: batch 128, context 1024,
50 epochs, LR .003, 10% linear warmup, AdamW betas .9/.95, WD .1, clip 1.
The paper does not specify post-warmup decay, tokenizer/preprocessing,
weight-decay exclusions, seed, or training PPL aggregation in sufficient detail.
We explicitly use the existing verified Pythia tokenizer/corpus and seed 42,
cosine decay to .1*peak LR (Pythia convention), and existing decay groups.
Log both fixed-model full-corpus PPL and online token-weighted epoch PPL.
No hyperparameter selection and no SGDM. No cloud provisioning.
"""
import argparse
from contextlib import ExitStack
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

from tune import analyze_activations, atomic_json

HERE=Path(__file__).resolve().parent
RUN="adamw-pythia70m-sieber2024-b128-lr0.003-e50"
EPOCHS=50
BATCH=128
CTX=1024

def epoch_report(root,ep,epoch):
    end=ep*epoch
    start=end-epoch
    nll=[]
    for step in range(start+1,end+1):
        p=root/"diagnostics"/"steps"/f"{step:08d}.json"
        v=json.loads(p.read_text())
        if v["step"]!=step or not v["finite"] or not math.isfinite(v["train_nll"]):
            raise RuntimeError(f"Invalid online training diagnostic {p}")
        nll.append(v["train_nll"])
    score=json.loads((root/f"metrics-{end:08d}.json").read_text())
    if not math.isfinite(score["train_full_ppl"]):
        raise RuntimeError("Missing finite full-corpus train PPL")
    spectral=json.loads((root/"spectral_records"/f"step-{end:08d}.json").read_text())["summary"]
    result=dict(epoch=ep,step=end,tokens_seen=score["tokens_seen"],
                train_full_ppl=score["train_full_ppl"],
                train_eval_tokens=score["train_eval_tokens"],
                train_online_epoch_ppl=math.exp(math.fsum(nll)/len(nll)),
                validation_ppl=score["validation_ppl"],test_ppl=score.get("test_ppl"),
                alpha=spectral.get("fixed_alpha_conf_k_over_M"),
                alpha_sqrt=spectral.get("alpha_sqrt_kM_conf"),
                valid=spectral["valid"],expected=spectral["expected"])
    p=root/"epoch_reports"/f"{ep:03d}.json"
    p.parent.mkdir(exist_ok=True)
    atomic_json(p,result)
    print("EPOCH",json.dumps(result),flush=True)

def archive(a,root,epoch):
    with (root/"spectra.log").open("a") as log:
        subprocess.run([a.ww_python,"-u",str(HERE/"tuned_spectra.py"),str(root)],
                       stdout=log,stderr=subprocess.STDOUT,check=True)
    analyze_activations(root)
    paths=sorted(root.glob("step-*.pt"))
    for p in paths:
        step=int(p.stem.split("-")[1])
        sp=root/"spectral_records"/(p.stem+".json")
        ap=root/"activation_records"/(p.stem+".json")
        r=json.loads(sp.read_text())["summary"]
        if r["expected"]!=36 or r["valid"]==0 or not ap.is_file():
            raise RuntimeError(f"Incomplete analysis for {p}")
        if step and step%epoch==0 and not (root/"epoch_reports"/f"{step//epoch:03d}.json").exists():
            epoch_report(root,step//epoch,epoch)
    # Retain all epoch boundary checkpoints and the latest checkpoint.
    # Intermediate checkpoint weights can be pruned only after archival.
    for p in paths[:-1]:
        step=int(p.stem.split("-")[1])
        if step%epoch:
            p.unlink()

def run(a):
    data=a.work/"data"
    if not (data/"data.json").is_file(): raise RuntimeError("Missing verified corpus")
    n=(data/"train.bin").stat().st_size//2
    # Same common-prefix packing as tuned_train.py.
    epoch=((n-1)//(256*CTX))*2
    total=epoch*EPOCHS
    warm=total//10
    if not epoch or total%10: raise RuntimeError("Unexpected epoch length")
    root=a.work/"runs"/RUN
    root.mkdir(parents=True,exist_ok=True)
    protocol=dict(reference="https://arxiv.org/html/2405.15731#A10.SS3",
        target_train_ppl=13.15,architecture="Pythia-70M standard softmax",
        batch=BATCH,context=CTX,epochs=EPOCHS,updates_per_epoch=epoch,
        updates=total,warmup_updates=warm,peak_lr=.003,min_lr_ratio=.1,
        betas=[.9,.95],weight_decay=.1,clip=1,seed=42,
        assumptions=["cosine decay to 10% peak LR","existing pinned tokenizer and raw WikiText-103 packing",
                     "fixed sequential order and common-prefix complete batches",
                     "decay matrices only","TPU bfloat16 autocast as configured in tpu_backend",
                     "full-corpus token-weighted fixed-model PPL plus online epoch PPL; paper aggregation unspecified"])
    receipt=a.work/"reference_protocol.json"
    if receipt.exists() and json.loads(receipt.read_text())!=protocol:
        raise RuntimeError("Existing reproduction protocol differs")
    atomic_json(receipt,protocol)
    print("PROTOCOL",json.dumps(protocol),flush=True)
    cmd=[sys.executable,"-u",str(HERE/"tuned_train.py"),"train",
        "--work",str(a.work),"--device","tpu","--microbatch","32",
        "--arm","adamw","--batch",str(BATCH),"--run-id",RUN,
        "--peak-lr",".003","--clip","1","--epochs",str(EPOCHS),
        "--schedule-steps",str(total),"--warmup-steps",str(warm),
        "--min-lr-ratio",".1","--full-train-eval"]
    while True:
        checkpoints=sorted(root.glob("step-*.pt"))
        if checkpoints: archive(a,root,epoch)
        start=int(checkpoints[-1].stem.split("-")[1]) if checkpoints else 0
        if start==total: break
        if start>total: raise RuntimeError("Checkpoint exceeds schedule")
        end=min(total,((start//epoch)+1)*epoch)
        if shutil.disk_usage(a.work).free<20*1024**3: raise RuntimeError("Low persistent disk space")
        print("TRAIN",start,end,flush=True)
        with (root/"training.log").open("a") as log:
            subprocess.run(cmd+["--stop-step",str(end)],stdout=log,stderr=subprocess.STDOUT,check=True)
        if not (root/f"step-{end:08d}.pt").is_file(): raise RuntimeError("Missing epoch endpoint")
    reports=[json.loads(p.read_text()) for p in sorted((root/"epoch_reports").glob("*.json"))]
    if len(reports)!=EPOCHS: raise RuntimeError("Missing epoch reports")
    atomic_json(a.work/"complete.json",dict(status="complete",final=reports[-1],epochs=EPOCHS))
    print("REPRODUCTION COMPLETE",json.dumps(reports[-1]),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,required=True)
    p.add_argument("--existing-work",type=Path,required=True)
    p.add_argument("--ww-python",required=True)
    a=p.parse_args()
    if a.work.resolve()==a.existing_work.resolve(): p.error("Use a new work directory")
    a.work.mkdir(parents=True,exist_ok=True)
    with ExitStack() as stack:
        locks=[a.existing_work/"campaign.lock",a.work/"campaign.lock"]
        other=a.existing_work.parent/"wiki103-adamw-annealing"/"campaign.lock"
        if other.exists(): locks.append(other)
        for path in locks:
            lock=stack.enter_context(path.open("a"))
            try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError: raise SystemExit(f"Active campaign: {path}")
        run(a)

if __name__=="__main__": main()
