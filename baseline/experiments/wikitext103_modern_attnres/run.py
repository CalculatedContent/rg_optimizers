#!/usr/bin/env python3
"""Matched WikiText-103 Pythia-14M baseline; use the existing instrumented trainer.

No resource allocation. All model weights are randomly initialized. The 70M
tokenizer/corpus is reused read-only; the 14M architecture is a separate config.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
P70 = HERE.parent / "wikitext103_pythia70m"
sys.path.insert(0, str(P70))

from tuned_train import check_data, train, RECIPE
import tuned_train
from model import Decoder, config
tuned_train.GPTNeoXForCausalLM = Decoder
import numpy as np

BATCH, CTX, MICRO, EPOCHS, SEED = 128, 1024, 32, 50, 42
LR = 0.001
RUN = "adamw-modern-attnres-b128-lr0.001-e50"
CONFIG_URL = "https://huggingface.co/EleutherAI/pythia-14m/blob/d31f659f077f9ea500c4d7faa999893d7f28cbdf/config.json"

def atomic(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)

def protocol(work):
    data = work / "data"
    identity = check_data(data)
    epoch = ((identity["tokens"]["train"] - 1) // (256 * CTX)) * 2
    total = epoch * EPOCHS
    if not epoch or total % 10:
        raise RuntimeError("Invalid epoch/warmup length")
    cfg = config()
    receipt = dict(architecture="Modern-29M-Full-AttnRes", config_source="https://arxiv.org/abs/2603.15031",
                   dataset="WikiText-103 raw v1; exact 70M token files",
                   data=identity, seed=SEED, batch=BATCH, microbatch=MICRO,
                   context=CTX, epochs=EPOCHS, steps_per_epoch=epoch,
                   total_steps=total, warmup_steps=total // 10,
                   peak_lr=LR, min_lr_ratio=0.1, weight_decay=0.1,
                   betas=[0.9, 0.95], clip=1.0,
                   init="Normal std .02; tied embeddings; zero depth pseudo-queries",
                   note="Matched WikiText experiment, not a Pile reproduction; LR is a starting point, not tuned.")
    return cfg, identity, receipt

def train_until(work, endpoint):
    cfg, identity, p = protocol(work)
    arrays = {s: np.memmap(work / "data" / (s + ".bin"), dtype="<u2", mode="r")
              for s in identity["tokens"]}
    args = argparse.Namespace(work=work, arm="adamw", device="tpu",
                              microbatch=MICRO, batch=BATCH, run_id=RUN)
    recipe = {**RECIPE, "epochs": EPOCHS, "batch": BATCH, "seed": SEED,
              "peak_lr": {**RECIPE["peak_lr"], "adamw": LR},
              "schedule_steps": p["total_steps"], "stop_step": endpoint,
              "warmup_steps": p["warmup_steps"], "min_lr_ratio": 0.1,
              "momentum": 0.9, "schedule": "cosine",
              "evaluate_test": True, "full_train_eval": True}
    train(args, cfg, arrays, identity, recipe)

def archive(work, root, epoch, ww_python):
    with (root / "spectra.log").open("a") as log:
        subprocess.run([ww_python, "-u", str(HERE / "analysis.py"), "spectra", str(root)],
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    with (root / "activations.log").open("a") as log:
        subprocess.run([sys.executable, "-u", str(HERE / "offline_activations.py"), str(root)],
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    out = root / "epoch_reports"
    out.mkdir(exist_ok=True)
    for ck in sorted(root.glob("step-*.pt")):
        step = int(ck.stem.split("-")[1])
        spectral = json.loads((root / "spectral_records" / (ck.stem + ".json")).read_text())["summary"]
        if spectral["expected"] != 42 or not (root / "activation_records" / (ck.stem + ".json")).is_file():
            raise RuntimeError(f"Incomplete analysis: {ck}")
        if step == 0 or step % epoch:
            continue
        path = out / f"{step // epoch:03d}.json"
        if path.exists():
            continue
        scores = json.loads((root / f"metrics-{step:08d}.json").read_text())
        nll = []
        for i in range(step - epoch + 1, step + 1):
            record = json.loads((root / "diagnostics" / "steps" / f"{i:08d}.json").read_text())
            if record["step"] != i or not record["finite"] or not math.isfinite(record["train_nll"]):
                raise RuntimeError(f"Invalid online training record {i}")
            nll.append(record["train_nll"])
        result = dict(epoch=step // epoch, step=step, tokens_seen=scores["tokens_seen"],
                      train_full_ppl=scores["train_full_ppl"],
                      train_eval_tokens=scores["train_eval_tokens"],
                      train_online_epoch_ppl=math.exp(math.fsum(nll) / len(nll)),
                      validation_ppl=scores["validation_ppl"], test_ppl=scores["test_ppl"],
                      vanilla_alpha=spectral.get("vanilla_alpha"),
                      alpha=spectral.get("fixed_alpha_conf_k_over_M"),
                      alpha_sqrt=spectral.get("alpha_sqrt_kM_conf"),
                      valid=spectral["valid"], expected=spectral["expected"])
        atomic(path, result)
        print("EPOCH", json.dumps(result), flush=True)
    rows = [json.loads(p.read_text()) for p in sorted(out.glob("*.json"))]
    if rows:
        tmp = root / "epoch_reports.csv.tmp"
        with tmp.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(root / "epoch_reports.csv")
    subprocess.run([sys.executable, str(HERE / "analysis.py"), "plots", str(root)], check=True)
    return rows

def status(work, text):
    tmp = work / "status.tmp"
    tmp.write_text(text + "\n")
    tmp.replace(work / "status")

def campaign(a):
    work = a.work
    _, _, p = protocol(work)
    receipt = work / "protocol.json"
    if receipt.exists() and json.loads(receipt.read_text()) != p:
        raise RuntimeError("Existing campaign protocol differs; do not overwrite")
    atomic(receipt, p)
    print("PROTOCOL", json.dumps(p), flush=True)
    root = work / "runs" / RUN
    root.mkdir(parents=True, exist_ok=True)
    total, epoch = p["total_steps"], p["steps_per_epoch"]
    if a.action == "analyze":
        if not list(root.glob("step-*.pt")):
            raise RuntimeError("No saved checkpoints")
        archive(work, root, epoch, a.ww_python)
        return
    while True:
        saved = sorted(root.glob("step-*.pt"))
        start = int(saved[-1].stem.split("-")[1]) if saved else 0
        if start > total:
            raise RuntimeError("Checkpoint exceeds full schedule")
        if saved:
            status(work, f"Analyzing checkpoints through step {start}/{total}")
            rows = archive(work, root, epoch, a.ww_python)
            # Keep all epoch-end and initial checkpoints. Quarter-epoch full optimizer
            # checkpoints may be pruned only after both analyses are durably archived.
            for ck in saved:
                step = int(ck.stem.split("-")[1])
                if step != start and step % epoch and (root/"spectral_records"/(ck.stem+".json")).is_file() and (root/"activation_records"/(ck.stem+".json")).is_file():
                    ck.unlink()
        if start == total:
            if len(rows) != EPOCHS:
                raise RuntimeError("Missing epoch reports")
            best = min(rows, key=lambda r: r["validation_ppl"])
            atomic(work / "complete.json", dict(status="complete", final=rows[-1],
                                                best_epoch_validation=best, epochs=EPOCHS))
            status(work, "COMPLETE: see epoch_reports.csv and trajectory.csv")
            return
        if (work / "pause.request").exists():
            status(work, f"PAUSED after durable checkpoint {start}/{total}")
            return
        # Retain all checkpoints. Budget ~0.2 GiB per remaining checkpoint plus headroom.
        remaining = max(1, EPOCHS - start // epoch + 4)
        if shutil.disk_usage(work).free < (10 + 0.4 * remaining) * 1024**3:
            raise RuntimeError("Insufficient disk for all remaining checkpoints and analysis")
        end = min(total, ((start // epoch) + 1) * epoch)
        status(work, f"Training steps {start} to {end}/{total}; warmup {p['warmup_steps']}")
        with (root / "training.log").open("a") as log:
            subprocess.run([sys.executable, "-u", str(HERE / "run.py"), "train-segment",
                            "--work", str(work), "--endpoint", str(end)],
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        if not (root / f"step-{end:08d}.pt").is_file():
            raise RuntimeError("Missing epoch endpoint")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "analyze", "train-segment", "protocol"))
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--ww-python")
    parser.add_argument("--endpoint", type=int)
    a = parser.parse_args()
    if a.action == "protocol":
        print(json.dumps(protocol(a.work)[2], indent=2))
    elif a.action == "train-segment":
        if a.endpoint is None or a.endpoint <= 0:
            parser.error("Positive endpoint required")
        train_until(a.work, a.endpoint)
    else:
        if not a.ww_python:
            parser.error("--ww-python required")
        campaign(a)

if __name__ == "__main__":
    main()
