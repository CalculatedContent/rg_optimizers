"""Shared entry point for individual trajectories, size ladders and combined designs."""
import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import tempfile
from functools import lru_cache
from collections import Counter
from pathlib import Path

WW = "8fcfe6d1b358b790921ea4e2d8050686bf1963d6"
EST = {"MLE": "ww", "Slope-MP": "sharp_mp"}
SPLITS = ("train", "test", "validation")


def plan(name):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("Use the plan basename")
    conf = json.loads(Path(name + ".json").read_text())
    with open(name + ".csv", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("Empty plan")
    groups, counts, seen = {}, Counter(), set()
    for r in rows:
        run = r["model"]
        r["step"] = int(r["step"])
        key = run, r["step"]
        if not run or key in seen or key[1] < 0:
            raise ValueError(f"Missing run, repeated or negative step {key}")
        seen.add(key)
        for k in ("main", "sha"):
            if not re.fullmatch("[0-9a-f]{40}", r[k]):
                raise ValueError(f"Unpinned {k} for {key}")
        fixed = tuple(r[k] for k in ("family", "nominal_M", "unit", "context"))
        if groups.setdefault(run, fixed) != fixed:
            raise ValueError(f"Inconsistent trajectory {run}")
        if r["unit"] == "epoch" and r["family"] == "Dynamic ALiBi":
            assert r["repo"] == "Lanni-ni/" + run + "_epoch" + str(r["step"])
        elif groups.setdefault((run,"repo"),r["repo"]) != r["repo"]:
            raise ValueError("Changed repo in trajectory")
        counts[run] += 1
    if conf["design"] not in ("training", "ladder", "combined", "panel"):
        raise ValueError("Unknown design")
    if conf["design"] == "training" and min(counts.values()) < 5:
        raise ValueError("Plan at least five checkpoints per training run")
    if conf["design"] == "panel":
        if max(counts.values()) != 1 or any(r["unit"] != "endpoint" for r in rows):
            raise ValueError("Only single-release controls are allowed in a panel")
    if conf["design"] not in ("training","panel"):
        if len({r["family"] for r in rows}) != 1 or len({float(r["nominal_M"]) for r in rows}) < 2:
            raise ValueError("A ladder requires one family and multiple sizes")
        if conf["design"] == "ladder" and max(counts.values()) != 1:
            raise ValueError("Use combined for ladders containing runs")
    return rows, conf


def split_text(spec, folder):
    from huggingface_hub import hf_hub_download
    if not re.fullmatch("[0-9a-f]{40}", spec["revision"]):
        raise ValueError("Pin the dataset commit")
    p = Path(hf_hub_download(repo_id=spec["dataset"], repo_type="dataset",
                             filename=spec["file"], revision=spec["revision"],
                             local_dir=folder))
    if p.suffix == ".parquet":
        import pyarrow.parquet as pq
        col = spec.get("column", "text")
        if "sample_rows" in spec:
            n = int(spec["sample_rows"])
            assert 1024 <= n <= 16384
            batch = next(pq.ParquetFile(p).iter_batches(batch_size=n, columns=[col]))
            return "\n\n".join(batch.column(0).to_pylist())
        return "\n\n".join(pq.read_table(p, columns=[col])[col].to_pylist())
    return p.read_text(encoding="utf-8")


@lru_cache(maxsize=6)
def cached_text(frozen):
    # Cache texts once per shard. Do not download the training file per step.
    with tempfile.TemporaryDirectory() as d:
        return split_text(json.loads(frozen),Path(d))


def error(ex):
    return f"{type(ex).__name__}: {ex}"[:600]


def fit(tensor, block, role, label):
    import numpy as np
    import torch
    import weightwatcher as ww
    seed = int(hashlib.sha256(f"{block}/{role}".encode()).hexdigest()[:8], 16)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    w = tensor.detach().cpu().double().contiguous()
    layer = torch.nn.Linear(w.size(1), w.size(0), bias=False, device="meta")
    layer.weight = torch.nn.Parameter(w.clone(), requires_grad=False)
    frame = ww.WeightWatcher(model=torch.nn.Sequential(layer)).analyze(
        ERG=True, traps=True, pl_package=EST[label], svd_method="accurate",
        plot=False, savefig=False, max_evals=100000, max_N=100000)
    if len(frame) != 1:
        raise ValueError(f"Expected one matrix, got {len(frame)} rows")
    row = frame.iloc[0]
    issues = []
    if row.get("status") != "success" or not np.isfinite(row.get("alpha", np.nan)) or row.alpha <= 1:
        issues.append(str(row.get("sharp_mp_error") or "power-law fit failed"))
    for field in ("ERG_gap", "num_traps"):
        if not np.isfinite(row.get(field, np.nan)) or (field == "num_traps" and row[field] < 0):
            issues.append(field + " unavailable")
    return frame.assign(ww_block=block, ww_role=role, ww_estimator=label,
                        ww_seed=seed, ww_error=" | ".join(issues))


def collect(r, conf, out, tmp):
    import pandas as pd
    import torch
    import weightwatcher as ww
    from measure import load, evaluate
    if ww.__version__ != "0.9.4":
        raise RuntimeError("Unexpected WeightWatcher version")
    try:
        model, tok, projections = load(r, tmp)
    except Exception as exc:
        if r.get("unit")!="endpoint" or r["raw"]:raise
        # No conversion of unknown architectures into a different model.
        # Preserve unambiguous raw tensor measurements when possible.
        import tensor_only
        from huggingface_hub import hf_hub_download
        r["native_error"]=error(exc)
        model,tok,projections=tensor_only.load(r,lambda filename: hf_hub_download(
            r["repo"],filename,revision=r["sha"],local_dir=tmp/"weights"))
    model.eval()
    scores, issues, frames = {}, [], []
    for split in SPLITS:
        if tok is None:
            issues.append(r.get('evaluation_error','No verified tokenizer/forward pass'))
            break
        spec = conf["splits"].get(split)
        if not spec:
            if split != "validation":
                issues.append(split + " source missing")
            continue
        try:
            text = cached_text(json.dumps(spec,sort_keys=True))
            result = evaluate(model, tok, r, text)
            if any(s["labels_sha"] == result["labels_sha"] for s in scores.values()):
                raise ValueError("Identical target tokens across splits")
            scores[split] = result
        except Exception as ex:
            issues.append(split + ": " + error(ex))
        finally:
            torch.set_num_threads(1)
    matrices = list(projections(model))
    roles = {"K", "Q", "V", "O", "up", "down"}
    if any(role == "gate" for _, role, _ in matrices):
        roles.add("gate")
    depth = getattr(model.config, "num_hidden_layers", None) or (max((b for b, _, _ in matrices), default=-1) + 1)
    expected = {(i, role) for i in range(depth) for role in roles}
    if not expected or len(matrices) != len(expected) or {(i, role) for i, role, _ in matrices} != expected:
        issues.append("Incomplete or duplicate projection layout")
    for b, role, tensor in matrices:
        try:
            squared = torch.linalg.svdvals(tensor.detach().cpu().double()).square()
            prob = squared[squared > 0] / squared.sum()
            rank = float(torch.exp(-torch.dot(prob, prob.log()))) if prob.numel() else None
        except Exception as ex:
            rank = None
            issues.append(f"Effective rank {b}/{role}: " + error(ex))
        for label in EST:
            try:
                frame = fit(tensor, b, role, label)
            except Exception as ex:
                frame = pd.DataFrame([dict(ww_block=b, ww_role=role, ww_estimator=label, ww_error=error(ex))])
            frame["gram_effective_rank"] = rank
            frames.append(frame)
    if not frames:
        issues.append("No WeightWatcher rows")
    else:
        df = pd.concat(frames, ignore_index=True)
        for key in ("family", "model", "nominal_M", "step", "sha", "unit"):
            df["run_" + key] = r[key]
        df.to_parquet(out / "metrics.parquet", compression="zstd", index=False)
        failed = int(df.ww_error.ne("").sum())
        if failed:
            issues.append(f"{failed} matrix/estimator rows flagged")
    return dict(scores=scores, issues=issues, rows=sum(map(len, frames)))


def worker(r, conf, index, root):
    out = root / str(index)
    out.mkdir(parents=True, exist_ok=False)
    record = dict(checkpoint=r, ww_commit=WW, code=os.getenv("GITHUB_SHA", "local"),
                  scores={}, rows=0, issues=[])
    try:
        with tempfile.TemporaryDirectory() as d:
            record.update(collect(r, conf, out, Path(d)))
    except Exception as ex:
        record["issues"].append(error(ex))
    (out / "record.json").write_text(json.dumps(record, indent=2, allow_nan=False))
    print(index, r["model"], r["step"], record["issues"] or "ok")


def summarize(rows, root):
    import pandas as pd
    report, frames, known, seen = [], [], {}, set()
    for i, r in enumerate(rows):
        folder = root / str(i)
        item = {k: r[k] for k in ("family", "model", "nominal_M", "step", "unit", "sha")}
        issues = []
        try:
            rec = json.loads((folder / "record.json").read_text())
            if any(rec["checkpoint"][k] != v for k, v in item.items()) or rec["ww_commit"] != WW:
                raise ValueError("Checkpoint or WeightWatcher mismatch")
            issues.extend(rec["issues"])
            weights = rec["checkpoint"].get("weights_sha256")
            if not weights:
                issues.append("Missing weight digest")
            elif (r["model"], weights) in seen:
                issues.append("Repeated weights")
            seen.add((r["model"], weights))
            for split in SPLITS:
                s = rec["scores"].get(split)
                if s is None:
                    if split != "validation":
                        issues.append("Missing " + split)
                    continue
                loss = math.fsum(s["nll"]) / s["targets"]
                if s["targets"] != 16384 or not math.isfinite(loss) or loss < 0 or not math.isclose(
                        loss, s["loss"]) or not math.isclose(math.exp(loss), s["ppl"]):
                    issues.append("Invalid " + split)
                    continue
                item[split + "_ppl"] = s["ppl"]
                signature = (s["target_sha"], s["labels_sha"], rec["checkpoint"].get("tokenizer_sha256"))
                if known.setdefault((r["model"], split), signature) != signature:
                    issues.append("Changed evaluation inputs for " + split)
            df = pd.read_parquet(folder / "metrics.parquet")
            if df.empty or len(df) != rec["rows"] or set(df.ww_estimator) != set(EST):
                issues.append("Missing WeightWatcher outputs")
            frames.append(df)
            item["rows"] = len(df)
        except Exception as ex:
            issues.append(error(ex))
        item.update(status="failed" if issues else "ok", reason=" | ".join(issues))
        report.append(item)
    root.mkdir(exist_ok=True)
    summary = pd.DataFrame(report)
    summary.to_csv(root / "summary.csv", index=False)
    if frames:
        pd.concat(frames, ignore_index=True).to_parquet(root / "metrics.parquet", compression="zstd", index=False)
    print(summary.status.value_counts().to_dict())
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("action", choices=["matrix", "worker", "summary"])
    parser.add_argument("index", type=int, nargs="?")
    args = parser.parse_args()
    rows, conf = plan(args.name)
    # Keep Actions fan-out bounded for long campaigns.
    shards = min(len(rows), int(conf.get("shards",128)), 128)
    if args.action == "matrix":
        print(json.dumps(list(range(shards))))
    elif args.action == "worker":
        for i in range(len(rows)*args.index//shards, len(rows)*(args.index+1)//shards):
            worker(rows[i], conf, i, Path("out"))
    else:
        summarize(rows, Path("out"))
