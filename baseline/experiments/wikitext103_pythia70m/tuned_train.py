"""Single-seed, from-scratch WikiText-103 pilot. No cloud resource allocation."""
import argparse
import fcntl
import hashlib
import json
import math
import time
from diagnostics import Diagnostics
import os
from pathlib import Path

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


def fixed_tpu_loss(model, data, start, count, ctx, micro, rt):
    # Right-padding the last evaluation batch preserves all targets and XLA shapes.
    ids = torch.zeros(micro*ctx, dtype=torch.long)
    targets = torch.full_like(ids, -100)
    buf = torch.from_numpy(np.array(data[start:start+count+1], dtype=np.int64))
    ids[:count] = buf[:-1]
    targets[:count] = buf[1:]
    with rt.autocast():
        logits = model(rt.put(ids.view(micro,ctx)), use_cache=False).logits
        return F.cross_entropy(logits.flatten(0,1),rt.put(targets.view(micro,ctx)).flatten(),reduction="sum")


def run_folder(args):
    return args.work / "runs" / (args.run_id if getattr(args,"run_id",None) else f"{args.arm}-b{args.batch}" if getattr(args,"batch",None) else args.arm)


def loss_sum(model, data, start, count, ctx, device):
    buf = torch.from_numpy(np.array(data[start:start+count+1],dtype=np.int64)).to(device)
    logits = model(buf[:-1].reshape(-1,ctx),use_cache=False).logits
    return F.cross_entropy(logits.reshape(-1,logits.shape[-1]),buf[1:],reduction="sum")


@torch.no_grad()
def eval_ppl(model, data, ctx, micro, device, rt=None):
    model.eval()
    total = used = 0
    for start in range(0,len(data)-1,micro*ctx):
        count = min(micro*ctx,len(data)-1-start)
        if count == 0:
            continue
        if rt:
            total += fixed_tpu_loss(model,data,start,count,ctx,micro,rt).item()
            used += count
            continue
        whole = count//ctx*ctx
        if whole:
            total += loss_sum(model,data,start,whole,ctx,device).item()
        if whole < count:
            total += loss_sum(model,data,start+whole,count-whole,count-whole,device).item()
        used += count
    model.train()
    return math.exp(total/used)


def save_metrics(root, scores):
    path = root / f"metrics-{scores['step']:08d}.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(scores, allow_nan=False) + "\n")
    temp.replace(path)


def train(args, config, arrays, identity, recipe, *, model_factory=None):
    device, arm = args.device, args.arm
    micro, ctx, batch = args.microbatch, recipe["context"], recipe["batch"]
    if micro < 1 or batch % micro:
        raise ValueError("microbatch must be a positive divisor of global batch")
    rt = None
    if device == "tpu":
        if micro % 8: raise ValueError("TPU microbatch must divide over eight chips")
        from tpu_backend import setup
        rt = setup(args.work)
        device = rt.device
    per_step = batch*ctx
    # Sweep arms consume identical training prefixes and sample identical token positions.
    quantum = 256*ctx if getattr(args,"batch",None) else per_step
    groups = (len(arrays["train"])-1)//quantum
    epoch = groups*(quantum//per_step)
    if epoch == 0:
        raise ValueError("Corpus smaller than one global update")
    total = recipe.get("schedule_steps") or epoch*recipe["epochs"]
    endpoint = min(total, recipe.get("stop_step") or total)
    sample = {e*epoch + (q*groups//4)*(quantum//per_step) for e in range(recipe["epochs"]) for q in range(4)} | {total}
    if recipe.get("eval_every"):
        sample = set(range(0,total+1,recipe["eval_every"])) | {total}
    sample.add(endpoint)
    if recipe.get("full_train_eval"):
        sample.update(range(0,total+1,epoch))
    torch.manual_seed(recipe["seed"])
    model = (model_factory or GPTNeoXForCausalLM)(config)
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode()); digest.update(tensor.detach().contiguous().numpy().tobytes())
    initial_hash = digest.hexdigest()
    if config.attention_dropout or config.hidden_dropout: raise ValueError("Resume requires deterministic zero-dropout protocol")
    model = model.to(device)
    if rt:
        for tensor in (*model.parameters(), *model.buffers()):
            rt.replicate(tensor)
    lr = recipe["peak_lr"][arm]
    if arm == "adamw":
        groups = [{"params": [p for p in model.parameters() if p.ndim>=2], "weight_decay": .1},
                  {"params": [p for p in model.parameters() if p.ndim<2], "weight_decay": 0.}]
        opt = torch.optim.AdamW(groups,lr=lr,betas=(.9,.95),capturable=bool(rt),foreach=False)
    else:
        if rt:
            from optim import TensorLrSGD
            opt = TensorLrSGD(model.parameters(),lr=lr,momentum=recipe.get("momentum",.9))
        else:
            opt = torch.optim.SGD(model.parameters(),lr=lr,momentum=recipe.get("momentum",.9))
    root = run_folder(args)
    root.mkdir(parents=True,exist_ok=True)
    with (root/"train.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        manifest = {"arm": arm, "recipe": {k:v for k,v in recipe.items() if k != "stop_step"},"data":identity, "model":config.to_dict(),
                    "microbatch":micro,"device":args.device, "updates_per_epoch":epoch,"initial_weights_sha256":initial_hash,"diagnostics_version":1}
        manifest = json.loads(json.dumps(manifest,default=str))
        file = root/"protocol.json"
        if file.exists() and json.loads(file.read_text()) != manifest:
            raise ValueError("Existing run protocol differs")
        if not file.exists():
            temp = file.with_suffix(".tmp")
            temp.write_text(json.dumps(manifest, indent=2))
            temp.replace(file)
        start = 0
        saved = sorted(root.glob("step-*.pt"))
        if saved:
            ck = torch.load(saved[-1],map_location="cpu",weights_only=True)
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["optimizer"])
            start = ck["metrics"]["step"]
            torch.set_rng_state(ck["cpu_rng"])
            save_metrics(root, ck["metrics"])
            del ck
        if start > endpoint: raise ValueError("Already beyond requested endpoint")
        diag = Diagnostics(root,model,opt,rt)
        began = time.monotonic()
        clip_count = 0
        interval_updates = 0
        for step in range(start,endpoint+1):
            if step in sample and (step != start or not saved):
                scores = {split+"_ppl":eval_ppl(model,arrays[split],ctx,micro,device,rt) for split in (("validation","test") if recipe.get("evaluate_test",True) else ("validation",))}
                if recipe.get("full_train_eval") and (step % epoch == 0 or step == total):
                    print(f"FULL TRAIN EVAL step {step}",flush=True)
                    scores["train_full_ppl"] = eval_ppl(model,arrays["train"],ctx,micro,device,rt)
                    scores["train_eval_tokens"] = len(arrays["train"])-1
                scores.update(step=step,tokens_seen=step*per_step,
                              train_minibatch_ppl=math.exp(last_nll) if step else None,
                              gradient_norm=last_norm if step else None,
                              clip_fraction=clip_count/max(1,interval_updates),
                              segment_elapsed_seconds=time.monotonic()-began)
                clip_count = interval_updates = 0
                target = root/f"step-{step:08d}.pt"
                temp = target.with_suffix(".tmp")
                payload = {"metrics":scores,"model":model.state_dict(),"optimizer":opt.state_dict(),"cpu_rng":torch.get_rng_state()}
                if rt:
                    from checkpoint import to_cpu
                    payload = to_cpu(payload)
                torch.save(payload,temp)
                del payload
                temp.replace(target)
                save_metrics(root, scores)
                print(json.dumps(scores),flush=True)
            if step == endpoint:
                break
            step_began = time.monotonic()
            diag.before(step+1)
            warm = recipe.get("warmup_steps") or max(1, round(total*recipe["warmup_fraction"]))
            factor = (step+1)/warm if step<warm else (1+math.cos(math.pi*(step-warm)/max(1,total-warm)))/2
            if step >= warm:
                floor = recipe.get("min_lr_ratio",0.)
                factor = 1. if recipe.get("schedule") == "constant" else floor+(1-floor)*factor
            for g in opt.param_groups:
                g["lr"] = rt.scalar(lr*factor) if rt else lr*factor
            opt.zero_grad(set_to_none=True)
            total_loss = torch.zeros((),device=device)
            for offset in range(0,per_step,micro*ctx):
                pos = (step%epoch)*per_step+offset
                loss = (fixed_tpu_loss(model,arrays["train"],pos,micro*ctx,ctx,micro,rt) if rt
                        else loss_sum(model,arrays["train"],pos,micro*ctx,ctx,device))/per_step
                diag.stop_capture()
                loss.backward()
                total_loss += loss.detach()
                if rt: rt.step()
            if rt:
                grads = [p.grad for p in model.parameters() if p.grad is not None]
                for grad in grads: rt.replicate(grad)
                gradient_stats = diag.gradients(step+1)
                norm = sum(g.float().square().sum() for g in grads).sqrt()
                scale = torch.clamp(recipe["clip"]/(norm + 1e-6),max=1.)
                for grad in grads: grad.mul_(scale)
                last_norm = norm.item()
                if not math.isfinite(last_norm): raise ValueError("Nonfinite TPU gradient")
            else:
                gradient_stats = diag.gradients(step+1)
                last_norm = torch.nn.utils.clip_grad_norm_(model.parameters(),recipe["clip"],error_if_nonfinite=True).item()
            clip_count += int(last_norm > recipe["clip"])
            interval_updates += 1
            old_weights = diag.pre_update(step+1)
            opt.step()
            if rt: rt.step(wait=True)
            last_nll = total_loss.item()
            diag.global_step(step+1,last_nll,lr*factor,last_norm,recipe["clip"],time.monotonic()-step_began)
            diag.after(step+1,old_weights,gradient_stats,lr*factor)
            if not math.isfinite(last_nll) or last_nll > 30: raise FloatingPointError("Divergent training loss")
            if rt and (step < 2 or (step+1)%25 == 0):
                print(f"{arm} batch {batch} step {step+1}/{total} train_nll {last_nll:.5f}",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","train","analyze"))
    parser.add_argument("--arm",choices=("adamw","sgdm"),default="adamw")
    parser.add_argument("--work",type=Path,required=True)
    parser.add_argument("--microbatch",type=int,default=2)
    parser.add_argument("--batch",type=int,choices=(32,64,128,256))
    parser.add_argument("--run-id",required=True)
    parser.add_argument("--peak-lr",type=float)
    parser.add_argument("--momentum",type=float,default=.9)
    parser.add_argument("--clip",type=float,default=1.)
    parser.add_argument("--epochs",type=int,default=3)
    parser.add_argument("--schedule-steps",type=int)
    parser.add_argument("--stop-step",type=int)
    parser.add_argument("--eval-every",type=int)
    parser.add_argument("--warmup-steps",type=int)
    parser.add_argument("--min-lr-ratio",type=float,default=0.)
    parser.add_argument("--schedule",choices=("cosine","constant"),default="cosine")
    parser.add_argument("--validation-only",action="store_true")
    parser.add_argument("--full-train-eval",action="store_true",help="Evaluate all training targets at epoch boundaries and final step")
    parser.add_argument("--device",choices=("cpu","cuda","tpu"),default="cpu")
    args=parser.parse_args()
    data=args.work/"data"
    if args.action=="prepare":
        data.mkdir(parents=True,exist_ok=True)
        with (data/"prepare.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            prepare(data)
    elif args.action=="analyze":
        from spectra import analyze
        analyze(run_folder(args))
    else:
        identity=check_data(data)
        arrays={s:np.memmap(data/(s+".bin"),dtype="<u2",mode="r") for s in identity["tokens"]}
        config = GPTNeoXConfig.from_pretrained(data)
        if args.device == "tpu":
            config._attn_implementation = "sdpa"
        if args.run_id and (Path(args.run_id).name != args.run_id or args.run_id in (".","..")): parser.error("Invalid run id")
        if args.peak_lr is not None and not (math.isfinite(args.peak_lr) and args.peak_lr>0): parser.error("Invalid LR")
        if not 0<=args.momentum<1 or not args.clip>0 or not 0<=args.min_lr_ratio<=1: parser.error("Invalid optimizer settings")
        for value in (args.epochs,args.schedule_steps,args.stop_step,args.eval_every,args.warmup_steps):
            if value is not None and value<=0: parser.error("Positive step counts required")
        train(args,config,arrays,identity,{**RECIPE,"batch":args.batch or RECIPE["batch"],"epochs":args.epochs,
            "peak_lr":{**RECIPE["peak_lr"],**({args.arm:args.peak_lr} if args.peak_lr is not None else {})},
            "momentum":args.momentum,"clip":args.clip,"schedule_steps":args.schedule_steps,"stop_step":args.stop_step,
            "eval_every":args.eval_every,"warmup_steps":args.warmup_steps,"min_lr_ratio":args.min_lr_ratio,
            "schedule":args.schedule,"evaluate_test":not args.validation_only,
            **({"full_train_eval":True} if args.full_train_eval else {})})
