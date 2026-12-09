#!/usr/bin/env python3
"""Matched WikiText-103 modern AttnRes baseline; use the existing instrumented trainer.

No resource allocation. All model weights are randomly initialized. The 70M
tokenizer/corpus is reused read-only; the modern architecture has a separate config.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
P70 = HERE.parent / "wikitext103_pythia70m"
sys.path.insert(1, str(P70))

from tuned_train import check_data, train, RECIPE, save_metrics
from model import config
from residual_model import build_decoder
import numpy as np

BATCH, CTX, MICRO, EPOCHS, SEED = 128, 1024, 32, 50, 42
LR = 0.001
RUN = "adamw-modern-attnres-b128-lr0.001-e50"
MODES = ("full", "gated", "hybrid", "depth", "head-gated-depth")


def run_name(mode):
    if mode == "full":
        return RUN
    return f"adamw-modern-{mode}-b128-lr0.001-e50"


def atomic(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)

def protocol(work, mode="full"):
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
    if mode == "head-gated-depth":
        from head_gated_depth_attention import GATE_INIT
        cfg.residual_mode = mode
        cfg.architecture_tag = "modern_full_attnres_head_gated_depth_v1"
        cfg.head_depth_gate_init = GATE_INIT
        cfg.depth_source_stride = 1
        receipt.update(
            architecture="Modern-29M-Full-AttnRes-Head-Gated-Depth-Attention",
            residual_mode=mode,
            depth_source_stride=1,
            depth_query="Independent depth softmax for each query head; shared GQA keys",
            depth_values="Blend current value and depth mixture using independent token-dependent query-head gates; recursively retain gated head values",
            head_depth_gate_init=GATE_INIT,
            gate_parameters=(cfg.num_hidden_layers-1)*cfg.num_attention_heads*(cfg.hidden_size//cfg.num_attention_heads+1),
            init="Bit-identical Full AttnRes backbone; zero gate weights, logit(0.05) biases; fresh training from scratch.",
            optimizer="AdamW",
            config_source=["https://arxiv.org/abs/2603.15031", "https://arxiv.org/abs/2606.05014"],
        )
    elif mode == "depth":
        cfg.residual_mode = mode
        cfg.architecture_tag = "modern_full_attnres_depth_v1"
        cfg.depth_source_stride = 1
        receipt.update(
            architecture="Modern-29M-Full-AttnRes-Depth-Attention",
            residual_mode=mode,
            depth_source_stride=1,
            depth_query="Mean of three normalized query heads in each GQA group",
            depth_values="Current raw value plus recursively mixed values from all previous blocks",
            config_source=["https://arxiv.org/abs/2603.15031", "https://arxiv.org/abs/2606.05014"],
            init="Identical parameters and initialization to the Full AttnRes baseline; no additional parameters.",
        )
    elif mode != "full":
        cfg.residual_mode = mode
        cfg.residual_streams = 4
        cfg.gate_rank = cfg.hidden_size // 8
        cfg.architecture_tag = f"modern_{mode}_v1"
        receipt.update(
            architecture=f"Modern-29M-backbone-{mode}",
            residual_mode=mode,
            streams=cfg.residual_streams,
            gate_rank=cfg.gate_rank,
            config_source=[
                "https://arxiv.org/abs/2603.15031",
                "https://huggingface.co/Qwen/Qwen4-35B-A3B",
            ],
            init="Same seed and backbone as Full AttnRes; low-rank four-stream residual gates.",
        )
        if mode == "hybrid":
            receipt["residual_read"] = "Equal mean of separately RMS-normalized depth and stream reads"
    return cfg, identity, receipt

def train_until(work, endpoint, mode="full"):
    cfg, identity, p = protocol(work, mode)
    arrays = {s: np.memmap(work / "data" / (s + ".bin"), dtype="<u2", mode="r")
              for s in identity["tokens"]}
    args = argparse.Namespace(work=work, arm="adamw", device="tpu",
                              microbatch=MICRO, batch=BATCH, run_id=run_name(mode))
    recipe = {**RECIPE, "epochs": EPOCHS, "batch": BATCH, "seed": SEED,
              "peak_lr": {**RECIPE["peak_lr"], "adamw": LR},
              "schedule_steps": p["total_steps"], "stop_step": endpoint,
              "warmup_steps": p["warmup_steps"], "min_lr_ratio": 0.1,
              "momentum": 0.9, "schedule": "cosine",
              "evaluate_test": True, "full_train_eval": True}
    train(args, cfg, arrays, identity, recipe, model_factory=lambda c: build_decoder(c, mode))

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
        if (spectral["expected"] != 42
                or not (root / "activation_records" / (ck.stem + ".json")).is_file()
                or not (root / "routing_records" / (ck.stem + ".csv")).is_file()):
            raise RuntimeError(f"Incomplete analysis: {ck}")
        if step == 0 or step % epoch:
            continue
        path = out / f"{step // epoch:03d}.json"
        if path.exists():
            continue
        metrics_file = root / f"metrics-{step:08d}.json"
        if not metrics_file.exists():
            # An interruption between the checkpoint rename and its sidecar write
            # leaves the authoritative copy of these metrics inside the checkpoint.
            import torch
            scores = torch.load(ck, map_location="cpu", weights_only=True)["metrics"]
            save_metrics(root, scores)
        else:
            scores = json.loads(metrics_file.read_text())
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
    if root.name == run_name("head-gated-depth"):
        subprocess.run([sys.executable, str(HERE / "head_gated_depth_attention" / "report.py"), str(root)], check=True)
    return rows

def status(work, text):
    tmp = work / "status.tmp"
    tmp.write_text(text + "\n")
    tmp.replace(work / "status")

def campaign(a):
    work = a.work
    _, _, p = protocol(work, a.residual_mode)
    receipt = work / "protocol.json"
    if receipt.exists() and json.loads(receipt.read_text()) != p:
        raise RuntimeError("Existing campaign protocol differs; do not overwrite")
    atomic(receipt, p)
    print("PROTOCOL", json.dumps(p), flush=True)
    root = work / "runs" / run_name(a.residual_mode)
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
        if start == total:
            if len(rows) != EPOCHS:
                raise RuntimeError("Missing epoch reports")
            best = min(rows, key=lambda r: r["validation_ppl"])
            atomic(work / "complete.json", dict(status="complete", final=rows[-1],
                                                best_epoch_validation=best, epochs=EPOCHS))
            status(work, "COMPLETE: see epoch_reports.csv and trajectory.csv")
            return
        if a.stop_at_unix is not None and time.time() >= a.stop_at_unix:
            status(work, f"PAUSED after overnight window at checkpoint {start}/{total}; use resume")
            return
        if (work / "pause.request").exists():
            status(work, f"PAUSED after durable checkpoint {start}/{total}")
            return
        # Let an available night make progress even if the disk cannot yet hold
        # all 50 epochs. Reserve an epoch of checkpoints and analysis headroom.
        typical_bytes = max([ck.stat().st_size for ck in saved] + [int(0.40 * 1024**3)])
        if shutil.disk_usage(work).free < 5 * typical_bytes + 5 * 1024**3:
            raise RuntimeError("Insufficient disk for the next epoch; free space and resume")
        end = min(total, ((start // epoch) + 1) * epoch)
        status(work, f"Training steps {start} to {end}/{total}; warmup {p['warmup_steps']}")
        with (root / "training.log").open("a") as log:
            subprocess.run([sys.executable, "-u", str(HERE / "run.py"), "train-segment",
                            "--work", str(work), "--endpoint", str(end),
                            "--residual-mode", a.residual_mode],
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        if not (root / f"step-{end:08d}.pt").is_file():
            raise RuntimeError("Missing epoch endpoint")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "analyze", "train-segment", "protocol"))
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--ww-python")
    parser.add_argument("--endpoint", type=int)
    parser.add_argument("--residual-mode", choices=MODES, default="full")
    parser.add_argument("--stop-at-unix", type=int,
                        help="Finish the current epoch and analysis, then pause at or after this time")
    a = parser.parse_args()
    if a.stop_at_unix is not None and (a.action != "start" or a.stop_at_unix <= 0):
        parser.error("--stop-at-unix requires start and a positive Unix timestamp")
    if a.action == "protocol":
        print(json.dumps(protocol(a.work, a.residual_mode)[2], indent=2))
    elif a.action == "train-segment":
        if a.endpoint is None or a.endpoint <= 0:
            parser.error("Positive endpoint required")
        train_until(a.work, a.endpoint, a.residual_mode)
    else:
        if not a.ww_python:
            parser.error("--ww-python required")
        campaign(a)

if __name__ == "__main__":
    main()
