"""Single-seed, from-scratch WikiText-103 pilot. No cloud resource allocation."""
import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile

import numpy as np
import torch
from torch.nn import functional as F
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

MODEL = "EleutherAI/pythia-70m"
MODEL_REV = "a39f36b100fe8a5377810d56c3f4789b9c53ac42"
DATA_REV = "b08601e04326c79dfdd32d625aee71d232d685c3"
SEED = 42
RECIPE = {"epochs": 3, "batch": 128, "context": 1024, "seed": SEED,
          "peak_lr": {"adamw": .003, "sgdm": .03}, "clip": 1., "warmup_fraction": .1}


def prepare(root):
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer
    root.mkdir(parents=True, exist_ok=True)
    receipt = root / "data.json"
    if receipt.exists():
        check_data(root)
        return
    tok = Tokenizer.from_file(hf_hub_download(MODEL, "tokenizer.json", revision=MODEL_REV))
    tok.no_truncation()
    tok.no_padding()
    # The pretrained tokenizer is reused. Model weights are randomly initialized.
    GPTNeoXConfig.from_pretrained(MODEL, revision=MODEL_REV).save_pretrained(root)
    info = {"model_revision": MODEL_REV, "data_revision": DATA_REV, "tokens": {}, "sha256": {}}
    for split, shards in (("train", 2), ("validation", 1), ("test", 1)):
        temp = root / (split + ".tmp")
        digest = hashlib.sha256()
        with temp.open("wb") as out:
            for i in range(shards):
                name = f"wikitext-103-raw-v1/{split}-{i:05d}-of-{shards:05d}.parquet"
                data = hf_hub_download("Salesforce/wikitext", name, repo_type="dataset", revision=DATA_REV)
                for b in pq.ParquetFile(data).iter_batches(batch_size=256, columns=["text"]):
                    strings = [x + "\n" for x in b.column(0).to_pylist()]
                    ids = [i for seq in tok.encode_batch(strings, add_special_tokens=False) for i in seq.ids]
                    raw = np.asarray(ids, dtype="<u2").tobytes()
                    out.write(raw)
                    digest.update(raw)
        info["tokens"][split] = temp.stat().st_size // 2
        info["sha256"][split] = digest.hexdigest()
        temp.replace(root / (split + ".bin"))
    temp = root / "data.json.tmp"
    temp.write_text(json.dumps(info, indent=2))
    temp.replace(receipt)


def check_data(root):
    info = json.loads((root / "data.json").read_text())
    if (info["data_revision"], info["model_revision"]) != (DATA_REV, MODEL_REV):
        raise ValueError("Data provenance differs from the pilot")
    for split in ("train", "validation", "test"):
        p = root / (split + ".bin")
        with p.open("rb") as f:
            if p.stat().st_size != 2 * info["tokens"][split] or hashlib.file_digest(f,"sha256").hexdigest() != info["sha256"][split]:
                raise ValueError(f"Token file failed verification: {p}")
    return info


def loss_sum(model, data, start, count, ctx, device):
    buf = torch.from_numpy(np.array(data[start:start+count+1],dtype=np.int64)).to(device)
    logits = model(buf[:-1].reshape(-1,ctx),use_cache=False).logits
    return F.cross_entropy(logits.reshape(-1,logits.shape[-1]),buf[1:],reduction="sum")


@torch.no_grad()
def eval_ppl(model, data, ctx, micro, device):
    model.eval()
    total = used = 0
    for start in range(0,len(data)-1,micro*ctx):
        count = min(micro*ctx,len(data)-1-start)
        if count == 0:
            continue
        whole = count//ctx*ctx
        if whole:
            total += loss_sum(model,data,start,whole,ctx,device).item()
        if whole < count:
            total += loss_sum(model,data,start+whole,count-whole,count-whole,device).item()
        used += count
    model.train()
    return math.exp(total/used)


def train(args, config, arrays, identity, recipe):
    device, arm = args.device, args.arm
    micro, ctx, batch = args.microbatch, recipe["context"], recipe["batch"]
    if micro < 1 or batch % micro:
        raise ValueError("microbatch must be a positive divisor of global batch")
    per_step = batch*ctx
    epoch = (len(arrays["train"])-1)//per_step
    if epoch == 0:
        raise ValueError("Corpus smaller than one global update")
    total = epoch*recipe["epochs"]
    sample = {e*epoch + (q*epoch)//4 for e in range(recipe["epochs"]) for q in range(4)} | {total}
    torch.manual_seed(recipe["seed"])
    model = GPTNeoXForCausalLM(config).to(device)
    lr = recipe["peak_lr"][arm]
    if arm == "adamw":
        groups = [{"params": [p for p in model.parameters() if p.ndim>=2], "weight_decay": .1},
                  {"params": [p for p in model.parameters() if p.ndim<2], "weight_decay": 0.}]
        opt = torch.optim.AdamW(groups,lr=lr,betas=(.9,.95))
    else:
        opt = torch.optim.SGD(model.parameters(),lr=lr,momentum=.9)
    root = args.work / "runs" / arm
    root.mkdir(parents=True,exist_ok=True)
    with (root/"train.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        manifest = {"arm": arm, "recipe": recipe,"data":identity, "model":config.to_dict(),
                    "microbatch":micro,"device":device, "updates_per_epoch":epoch}
        manifest = json.loads(json.dumps(manifest,default=str))
        file = root/"protocol.json"
        if file.exists() and json.loads(file.read_text()) != manifest:
            raise ValueError("Existing run protocol differs")
        if not file.exists():
            file.write_text(json.dumps(manifest,indent=2))
        start = 0
        saved = sorted(root.glob("step-*.pt"))
        if saved:
            ck = torch.load(saved[-1],map_location="cpu",weights_only=True)
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["optimizer"])
            start = ck["metrics"]["step"]
            del ck
        for step in range(start,total+1):
            if step in sample and (step != start or not saved):
                scores = {split+"_ppl":eval_ppl(model,arrays[split],ctx,micro,device) for split in ("validation","test")}
                scores.update(step=step,tokens_seen=step*per_step,
                              train_minibatch_ppl=math.exp(last_nll) if step else None)
                target = root/f"step-{step:08d}.pt"
                temp = target.with_suffix(".tmp")
                torch.save({"metrics":scores,"model":model.state_dict(),"optimizer":opt.state_dict()},temp)
                temp.replace(target)
                print(json.dumps(scores),flush=True)
            if step == total:
                break
            warm = max(1, round(total*recipe["warmup_fraction"]))
            factor = (step+1)/warm if step<warm else (1+math.cos(math.pi*(step-warm)/max(1,total-warm)))/2
            for g in opt.param_groups:
                g["lr"] = lr*factor
            opt.zero_grad(set_to_none=True)
            total_loss = torch.zeros((),device=device)
            for offset in range(0,per_step,micro*ctx):
                loss = loss_sum(model,arrays["train"],(step%epoch)*per_step+offset,micro*ctx,ctx,device)/per_step
                loss.backward()
                total_loss += loss.detach()
            torch.nn.utils.clip_grad_norm_(model.parameters(),recipe["clip"],error_if_nonfinite=True)
            opt.step()
            last_nll = total_loss.item()


def analyze(root):
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent / "stock_gpt2_sgdm_december_20261204"))
    from metrics import WW_COMMON_OPTIONS, _frame_rows, _normalize_fit, _weightwatcher_analyzer
    summary, layers = [], []
    for p in sorted(root.glob("step-*.pt")):
        ck = torch.load(p,map_location="cpu",weights_only=True)
        state, scores = ck["model"], ck["metrics"]
        matrices = {}
        i = 0
        while f"gpt_neox.layers.{i}.attention.query_key_value.weight" in state:
            prefix=f"gpt_neox.layers.{i}."
            w=state[prefix+"attention.query_key_value.weight"]
            heads=json.loads((root/"protocol.json").read_text())["model"]["num_attention_heads"]
            # NeoX packs Q, K, V inside each head.
            for role, part in zip(("Q","K","V"),w.reshape(heads,3,-1,w.shape[1]).unbind(1)):
                matrices[f"L{i}_{role}"]=part.reshape(-1,w.shape[1])
            for role,key in (("O","attention.dense"),("MLP_IN","mlp.dense_h_to_4h"),("MLP_OUT","mlp.dense_4h_to_h")):
                matrices[f"L{i}_{role}"]=state[prefix+key+".weight"]
            i+=1
        if not matrices:
            raise ValueError("No NeoX block matrices")
        random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
        frame=_weightwatcher_analyzer(matrices,**WW_COMMON_OPTIONS,fix_fingers="clip_xmax")
        found,extra=_frame_rows(frame,list(matrices))
        if extra: raise ValueError("Unexpected WeightWatcher rows")
        weights,products=[],[]
        for key,w in matrices.items():
            fit=_normalize_fit(found.get(key),"clip_xmax")
            a,d,k,m=fit["alpha"],fit["D"],fit["n_tail"],min(w.shape)
            weight=None
            if fit["status"]=="success" and 0<k<=m:
                weight=(k/m)/(d+.02)
                weights.append(weight); products.append(weight*a)
            layers.append(dict(step=scores["step"],matrix=key,alpha_fixed=a,KS_D=d,k=k,M=m,weight=weight,
                               status=fit["status"],reason=fit["reason"]))
        summary.append(dict(**scores,fixed_alpha_conf_k_over_M=math.fsum(products)/math.fsum(weights) if weights else None,
                            valid=len(weights),expected=len(matrices)))
    if not summary: raise ValueError("No checkpoints to analyze")
    for name,rows in (("layers",layers),("trajectory",summary)):
        with tempfile.NamedTemporaryFile("w",dir=root,delete=False,newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader();writer.writerows(rows)
        os.replace(f.name,root/(name+".csv"))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","train","analyze"))
    parser.add_argument("--arm",choices=("adamw","sgdm"),default="adamw")
    parser.add_argument("--work",type=Path,required=True)
    parser.add_argument("--microbatch",type=int,default=2)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    args=parser.parse_args()
    data=args.work/"data"
    if args.action=="prepare":
        data.mkdir(parents=True,exist_ok=True)
        with (data/"prepare.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            prepare(data)
    elif args.action=="analyze":
        analyze(args.work/"runs"/args.arm)
    else:
        identity=check_data(data)
        arrays={s:np.memmap(data/(s+".bin"),dtype="<u2",mode="r") for s in identity["tokens"]}
        train(args,GPTNeoXConfig.from_pretrained(data),arrays,identity,RECIPE)
