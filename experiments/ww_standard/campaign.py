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

from inventory import matrix_inventory, check_inventory

WW = "1bdc370e446a772f0c77f62ea8905817bab9ccc9"
SVD_METHOD = "fast"
EST = {"MLE": "ww", "Slope-MP": "sharp_mp"}
SPLITS = ("test", "validation", "train")
TARGETS = 16384


def test_source(conf):
    spec = conf.get("splits", {}).get("test")
    if (not isinstance(spec, dict) or not spec.get("dataset") or not spec.get("file")
            or not re.fullmatch("[0-9a-f]{40}", spec.get("revision", ""))):
        raise ValueError("Provide a pinned test dataset, revision and file before collection")
    return spec


def plan(name):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("Use the plan basename")
    conf = json.loads(Path(name + ".json").read_text())
    test_source(conf)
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
        if r.get("reuse_from") and (not re.fullmatch(r"\d+-\d+/\d+", r["reuse_from"])
                                   or not re.fullmatch("[0-9a-f]{64}", r.get("expected_lfs", ""))):
            raise ValueError(f"Missing original matrix record or weight digest for {key}")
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


# Per-estimator fields emitted by 0.9.5 without a backend namespace in single-fit mode.
FIT_FIELDS = frozenset("""
    alpha alpha_weighted log_alpha_norm xmin xmax D sigma num_pl_spikes
    status warning pl_backend_used pl_fit_precision num_fingers raw_alpha Lambda
""".split())


def fit_rows(frame, block, role, seed, dimension):
    """Restore the two single-fit schemas without mixing estimator diagnostics."""
    import numpy as np
    import pandas as pd
    from weightwatcher.constants import POWERLAW_PREFIXES
    if len(frame) != 1 or not frame.columns.is_unique:
        raise ValueError("Expected one matrix with distinct multi-fit columns")
    wide = frame.iloc[0].to_dict()
    prefixes = tuple(POWERLAW_PREFIXES[pkg] for pkg in EST.values())
    common = {k: v for k, v in wide.items() if not k.startswith(prefixes)}
    rank = common.get("energy_effective_rank", np.nan)
    errors = []
    if (common.get("original_rank") != dimension or common.get("num_evals") != dimension
            or not np.isfinite(rank) or rank <= 0):
        errors.append("Full Gram effective rank unavailable")
        rank = np.nan
    if not np.isfinite(common.get("num_traps", np.nan)) or common["num_traps"] < 0:
        errors.append("num_traps unavailable")
    rows = []
    for label, package in EST.items():
        prefix = POWERLAW_PREFIXES[package]
        row = common.copy()
        for key, value in wide.items():
            if not key.startswith(prefix):
                continue
            name = key[len(prefix):]
            if (package == "sharp_mp" and name not in FIT_FIELDS
                    and not name.startswith(("detX_", "ERG_gap", "num_ERG_spikes"))):
                name = package + "_" + name
            if name in row:
                raise ValueError(f"Ambiguous WeightWatcher field: {key}")
            row[name] = value
        issues = errors.copy()
        row.setdefault("status", "failed")
        row.setdefault("alpha", np.nan)
        if row["status"] != "success" or not np.isfinite(row["alpha"]) or row["alpha"] <= 1:
            issues.append(str(row.get("sharp_mp_error") or "power-law fit failed"))
        if not np.isfinite(row.get("ERG_gap", np.nan)):
            issues.append("ERG_gap unavailable")
        row.update(ww_block=block, ww_role=role, ww_estimator=label, ww_seed=seed,
                   gram_effective_rank=rank, ww_error=" | ".join(issues))
        rows.append(row)
    return pd.DataFrame(rows)


def fit(tensor, block, role, *, vectors=False):
    """One measured spectrum per matrix. Trap controls use randomized spectra."""
    import numpy as np
    import torch
    import weightwatcher as ww
    seed = int(hashlib.sha256(f"{block}/{role}".encode()).hexdigest()[:8], 16)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    w = tensor.detach().cpu().double().contiguous()
    layer = torch.nn.Linear(w.size(1), w.size(0), bias=False, device="meta")
    # Conversion from the checkpoint dtype already made a private copy.
    if w.data_ptr() == tensor.data_ptr():
        w = w.clone()
    layer.weight = torch.nn.Parameter(w, requires_grad=False)
    frame = ww.WeightWatcher(model=torch.nn.Sequential(layer)).analyze(
        ERG=True, traps=True, vectors=vectors, pl_package=list(EST.values()), all_prefixes=True,
        svd_method=SVD_METHOD, fix_fingers=False, plot=False, savefig=False,
        min_evals=1, max_evals=max(100000, min(w.shape)), max_N=max(100000, max(w.shape)))
    return fit_rows(frame, block, role, seed, min(w.shape))


def check_score(s, width):
    """Check the actual held-out run before any spectral computation."""
    width = int(width)
    if width <= 0 or width >= TARGETS or TARGETS % width:
        raise ValueError("Invalid evaluation window size")
    nll, starts = s["nll"], s["window_starts"]
    if (s["targets"] != TARGETS or len(nll) * width != TARGETS or len(starts) != len(nll)
            or any(type(i) is not int or i < 0 for i in starts)
            or any(b - a <= width for a, b in zip(starts, starts[1:]))):
        raise ValueError("Incomplete or overlapping evaluation windows")
    if any(not math.isfinite(v) or v < 0 for v in nll):
        raise ValueError("Invalid per-window NLL")
    loss = math.fsum(nll) / TARGETS
    if (not math.isfinite(s["loss"]) or not math.isfinite(s["ppl"]) or s["ppl"] < 1
            or not math.isclose(loss, s["loss"]) or not math.isclose(math.exp(loss), s["ppl"])):
        raise ValueError("Loss or perplexity disagrees with window NLLs")
    for key in ("target_sha", "labels_sha"):
        if not re.fullmatch("[0-9a-f]{64}", s[key]):
            raise ValueError("Missing or invalid " + key)


def score_split(model, tok, r, spec):
    import torch
    from measure import evaluate
    try:
        result = evaluate(model, tok, r, cached_text(json.dumps(spec, sort_keys=True)))
        check_score(result, r["context"])
        return result
    finally:
        torch.set_num_threads(1)


def collect(r, conf, out, tmp):
    from measure import load
    # Score this exact checkpoint once. No fallback to a tensor-only loader.
    try:
        spec = test_source(conf)
        model, tok, projections = load(r, tmp)
        if tok is None:
            raise ValueError(r.get("evaluation_error") or "No verified tokenizer or forward pass")
        if r.get("reuse_from") and (not r.get("expected_lfs") or r.get("weights_sha256") != r["expected_lfs"]):
            raise ValueError("Weight digest differs from the original spectral measurement")
        model.eval()
        test = score_split(model, tok, r, spec)
    except Exception as ex:
        return dict(preflight="skipped", scores={}, rows=0, issues=["Test perplexity: " + error(ex)])
    print("Test perplexity passed", r["model"], r["step"], test["ppl"], flush=True)
    scores, issues = {"test": test}, []
    for split in SPLITS[1:]:
        spec = conf["splits"].get(split)
        if not spec:
            continue
        try:
            result = score_split(model, tok, r, spec)
            if any(s["labels_sha"] == result["labels_sha"] for s in scores.values()):
                raise ValueError("Identical target tokens across splits")
            scores[split] = result
        except Exception as ex:
            issues.append(split + ": " + error(ex))
    if r.get("reuse_from"):
        print("Retain existing spectra", r["reuse_from"], flush=True)
        return dict(preflight="passed", scores=scores, issues=issues, rows=0, reuse_from=r["reuse_from"])
    rows = 0
    try:
        rows = analyze_matrices(r, model, projections, out, issues)
    except Exception as ex:
        issues.append("WeightWatcher: " + error(ex))
    return dict(preflight="passed", scores=scores, issues=issues, rows=rows,
                ww_version="0.9.5", ww_fit_mode="shared_spectrum", ww_estimators=EST)


def analyze_matrices(r, model, projections, out, issues):
    import pandas as pd
    import weightwatcher as ww
    from weightwatcher import RMT_Util as rmt
    if ww.__version__ != "0.9.5":
        raise RuntimeError("Unexpected WeightWatcher version")
    frames = []
    # Only after all scoring, restore the exact native values to bound memory
    # during the 128000 x 2048 vocabulary SVD.
    if r.get("architecture") == "nemotron" and r.get("bf16_source"):
        model.bfloat16()
        model.tie_weights()
    logical = list(projections(model))
    matrices = matrix_inventory(model, lambda _: logical)
    r["matrix_inventory"] = [
        dict(block=b, role=role, shape=list(tensor.shape),
             scope=meta["ww_scope"], names=meta["ww_names"])
        for b, role, tensor, meta in matrices]
    roles = {"K", "Q", "V", "O", "up", "down"}
    if any(role == "gate" for _, role, _ in logical):
        roles.add("gate")
    depth = getattr(model.config, "num_hidden_layers", None) or (max((b for b, _, _ in logical), default=-1) + 1)
    expected = {(i, role) for i in range(depth) for role in roles}
    if not expected or len(logical) != len(expected) or {(i, role) for i, role, _ in logical} != expected:
        issues.append("Incomplete or duplicate projection layout")
    for b, role, tensor, meta in matrices:
        try:
            frame = fit(tensor, b, role)
        except Exception as ex:
            # An exception before either fit returns still leaves two explicit records.
            frame = pd.DataFrame([
                dict(ww_block=b, ww_role=role, ww_estimator=label, status="failed",
                     alpha=math.nan, gram_effective_rank=math.nan, ww_error=error(ex))
                for label in EST])
        frames.append(frame.assign(**meta))
    if not frames:
        issues.append("No WeightWatcher rows")
    else:
        df = pd.concat(frames, ignore_index=True)
        # Record the backend selected at import by the pinned WW 0.9.5 solver.
        df["ww_svd_method"] = SVD_METHOD
        df["ww_svd_backend"] = "cpu"
        if SVD_METHOD == "fast":
            if rmt._cuda_available:
                df["ww_svd_backend"] = "cuda"
            elif rmt._tpu_device is not None:
                df["ww_svd_backend"] = "tpu"
        for key in ("family", "model", "nominal_M", "step", "sha", "unit"):
            df["run_" + key] = r[key]
        df.to_parquet(out / "metrics.parquet", compression="zstd", index=False)
        failed = int(df.ww_error.ne("").sum())
        if failed:
            issues.append(f"{failed} matrix/estimator rows flagged")
    return sum(map(len, frames))


def worker(r, conf, index, root):
    out = root / str(index)
    out.mkdir(parents=True, exist_ok=False)
    record = dict(checkpoint=r, ww_commit=WW, code=os.getenv("GITHUB_SHA", "local"),
                  preflight="error", scores={}, rows=0, issues=[])
    try:
        with tempfile.TemporaryDirectory() as d:
            record.update(collect(r, conf, out, Path(d)))
    except Exception as ex:
        record["issues"].append(error(ex))
    (out / "record.json").write_text(json.dumps(record, indent=2, allow_nan=False))
    print(index, r["model"], r["step"], record["preflight"], record["issues"] or "ok", flush=True)


def summarize(rows, root):
    import pandas as pd
    report, frames, known, seen = [], [], {}, set()
    for i, r in enumerate(rows):
        folder = root / str(i)
        identity = {k: r[k] for k in ("family", "model", "nominal_M", "step", "unit", "sha")}
        item = dict(identity, preflight="unknown", test_ppl=None, rows=0, reuse_from="")
        issues = []
        try:
            rec = json.loads((folder / "record.json").read_text())
            if any(rec["checkpoint"][k] != v for k, v in identity.items()) or rec["ww_commit"] != WW:
                raise ValueError("Checkpoint or WeightWatcher mismatch")
            issues.extend(rec["issues"])
            if rec.get("preflight") == "skipped":
                if rec["rows"] or rec["scores"] or (folder / "metrics.parquet").exists():
                    raise ValueError("Unexpected measurements for skipped checkpoint")
                item.update(preflight="skipped", status="skipped", reason=" | ".join(issues))
                report.append(item)
                continue
            if rec.get("preflight") != "passed":
                raise ValueError("No successful perplexity preflight")
            check_score(rec["scores"]["test"], r["context"])
            item["preflight"] = "passed"
            weights = rec["checkpoint"].get("weights_sha256")
            if not weights:
                issues.append("Missing weight digest")
            elif (r["model"], weights) in seen:
                issues.append("Repeated weights")
            seen.add((r["model"], weights))
            for split in SPLITS:
                s = rec["scores"].get(split)
                if s is None:
                    continue
                try:
                    check_score(s, r["context"])
                except (ValueError, KeyError, TypeError, OverflowError):
                    issues.append("Invalid " + split)
                    continue
                item[split + "_ppl"] = s["ppl"]
                signature = (s["target_sha"], s["labels_sha"], rec["checkpoint"].get("tokenizer_sha256"))
                if known.setdefault((r["model"], split), signature) != signature:
                    issues.append("Changed evaluation inputs for " + split)
            if r.get("reuse_from"):
                if (rec.get("reuse_from") != r["reuse_from"] or weights != r.get("expected_lfs")
                        or rec["rows"] or (folder / "metrics.parquet").exists()):
                    raise ValueError("Inconsistent original spectrum reference")
                item["reuse_from"] = r["reuse_from"]
                item.update(status="failed" if issues else "reused", reason=" | ".join(issues))
                report.append(item)
                continue
            df = pd.read_parquet(folder / "metrics.parquet")
            if df.empty or len(df) != rec["rows"] or set(df.ww_estimator) != set(EST):
                issues.append("Missing WeightWatcher outputs")
            item["native_matrices"] = check_inventory(rec["checkpoint"], df)
            item["derived_matrices"] = len(rec["checkpoint"]["matrix_inventory"]) - item["native_matrices"]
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
    print("### Test perplexity before WeightWatcher")
    print()
    print("| Checkpoints | Test PPL verified | Skipped before analysis | Unverified or missing | New matrices | Reused matrices |")
    print("|---:|---:|---:|---:|---:|---:|")
    print(f"| {len(summary)} | {sum(summary.preflight == 'passed')} | "
          f"{sum(summary.preflight == 'skipped')} | {sum(summary.preflight == 'unknown')} | "
          f"{sum(summary.rows > 0)} | {sum(summary.reuse_from != '')} |")
    print("\nSee `summary.csv` for checkpoint scores, skip reasons and analysis errors.")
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
        if args.name == "luciole_stride10":
            from luciole_summary import report
            report(rows, Path("out"))
