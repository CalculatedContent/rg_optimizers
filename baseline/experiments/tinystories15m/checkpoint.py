"""Inspect the released stories15M checkpoint. Default mode only inventories shapes."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import torch

SHARED = Path(__file__).resolve().parent.parent / "stock_gpt2_sgdm_december_20261204"
sys.path.insert(0, str(SHARED))
SHA = "3da00c0fef684f3f83b457736837c46ab55e92a26662b61d6104de2d271c708d"
ROLES = ("attention.wq", "attention.wk", "attention.wv", "attention.wo",
         "feed_forward.w1", "feed_forward.w2", "feed_forward.w3")


def matrices(path):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA:
            raise ValueError("Checksum differs from the released stories15M.pt file")
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    state = {k.removeprefix("_orig_mod."): v for k, v in ckpt["model"].items()}
    result = {}
    for i in range(6):
        for role in ROLES:
            key = f"layers.{i}.{role}.weight"
            w = state[key]
            if w.ndim != 2 or min(w.shape) != 288:
                raise ValueError(f"Unexpected matrix {key}: {w.shape}")
            result[key] = w
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--fit", action="store_true")
    args = parser.parse_args()
    data = matrices(args.checkpoint)
    if not args.fit:
        print(json.dumps({k: list(v.shape) for k, v in data.items()}, indent=2))
        return
    from metrics import WW_COMMON_OPTIONS, _frame_rows, _normalize_fit, _weightwatcher_analyzer
    import random
    import numpy as np
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    names = {k.replace(".", "_"): k for k in data}
    frame = _weightwatcher_analyzer({name: data[key] for name, key in names.items()},
                                   **WW_COMMON_OPTIONS, fix_fingers="clip_xmax")
    rows, unknown = _frame_rows(frame, list(names))
    if unknown:
        raise ValueError("Unmatched WeightWatcher rows")
    out = csv.writer(sys.stdout)
    out.writerow(("matrix", "M", "k", "alpha_fixed", "KS_D", "status", "reason"))
    weights, products = [], []
    for name, key in names.items():
        fit = _normalize_fit(rows.get(name), "clip_xmax")
        m = min(data[key].shape)
        k = fit["n_tail"]
        status, reason = fit["status"], fit["reason"]
        if status == "success":
            if 0 < k <= m:
                weights.append(k / m)
                products.append(fit["alpha"] * k / m)
            else:
                status, reason = "invalid", "tail_count_out_of_range"
        out.writerow((key, m, k, fit["alpha"], fit["D"], status, reason))
    print(json.dumps(dict(valid=len(weights), total=len(data),
                          fixed_alpha_k_over_M=sum(products)/sum(weights) if weights else None)),
          file=sys.stderr)


if __name__ == "__main__":
    main()
