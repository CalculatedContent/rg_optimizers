"""Fit each finalist checkpoint with the native TPU WeightWatcher installation."""
import argparse
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch

from checkpoint import block_matrices, tpu_options
from metrics import (
    KS_EPSILON, WW_COMMON_OPTIONS, _csv_write, _frame_rows, _normalize_fit,
    _weightwatcher_analyzer, write_json,
)


def measure(checkpoint_path, options):
    started = time.monotonic()
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    scores = ckpt["metrics"]
    if scores["step"] != int(checkpoint_path.stem.split("-")[1]):
        raise ValueError(f"Step mismatch in {checkpoint_path}")
    matrices = block_matrices(ckpt["model"])
    names = {key.replace(".", "_"): key for key in matrices}
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    frame = _weightwatcher_analyzer({name: matrices[key] for name, key in names.items()},
                                    **options)
    native, unknown = _frame_rows(frame, list(names))
    if unknown:
        raise ValueError("WeightWatcher returned unexpected matrix names")
    layers = []
    for name, key in names.items():
        fit = _normalize_fit(native.get(name), "clip_xmax")
        m = min(matrices[key].shape)
        k = fit["n_tail"]
        weight = None
        if fit["status"] == "success":
            if 0 < k <= m:
                weight = (k / m) / (fit["D"] + KS_EPSILON)
            else:
                fit.update(status="invalid", reason="tail count outside matrix dimensions")
        layers.append(dict(step=scores["step"], matrix=key, M=m, k=k, KS_D=fit["D"],
                           alpha_fixed=fit["alpha"], weight=weight, ERG_gap=fit["ERG_gap"],
                           status=fit["status"], reason=fit["reason"]))
    valid = [row for row in layers if row["weight"] is not None]
    weighted_alpha = (math.fsum(r["weight"] * r["alpha_fixed"] for r in valid)
                      / math.fsum(r["weight"] for r in valid)) if valid else None
    summary = dict(**scores, fixed_alpha_conf_k_over_M=weighted_alpha,
                   valid_matrices=len(valid), total_matrices=len(matrices),
                   weightwatcher_seconds=time.monotonic() - started)
    return dict(summary=summary, layers=layers, native=native)


def analyze(root):
    options = {**WW_COMMON_OPTIONS, **tpu_options(), "fix_fingers": "clip_xmax"}
    checkpoints = sorted(root.glob("step-*.pt"))
    if not checkpoints:
        raise ValueError(f"No saved training checkpoints in {root}")
    cache = root / "spectra"
    cache.mkdir(exist_ok=True)
    summaries, layers = [], []
    for path in checkpoints:
        receipt = cache / (path.stem + ".json")
        stat = path.stat()
        identity = dict(schema=1, bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)
        result = json.loads(receipt.read_text()) if receipt.exists() else {}
        if result.get("checkpoint") != identity or not result.get("summary", {}).get("valid_matrices"):
            print(f"WeightWatcher: {root.name}/{path.name}", flush=True)
            result = measure(path, options)
            write_json(receipt, {**result, "checkpoint": identity, "options": options})
        summaries.append(result["summary"])
        layers.extend(result["layers"])
    _csv_write(root / "layers.csv", layers)
    _csv_write(root / "trajectory.csv", summaries)
    if any(row["valid_matrices"] == 0 for row in summaries):
        raise RuntimeError("A checkpoint has no valid fits. Inspect layers.csv.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    analyze(parser.parse_args().run_dir)
