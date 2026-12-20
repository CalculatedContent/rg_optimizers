"""Compute one or more complete shards from an immutable checkpoint manifest."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import time
import zipfile

import numpy as np
from scipy.linalg import eigvalsh
from scipy.linalg.blas import dsyrk
from threadpoolctl import threadpool_limits
import torch
import weightwatcher

from diagnostics import common
from fit import fit
from plan import MODELS
from roles import projections
from weights import tensors


def spectrum(matrix):
    """Return squared singular values in ascending order without scaling or centering."""
    if matrix.shape[0] > matrix.shape[1]:
        matrix = matrix.T
    m, n = matrix.shape
    # Keep the small Gram triangle. Never materialize a full fp64 embedding.
    gram = np.zeros((m, m), dtype=np.float64, order="F")
    with threadpool_limits(limits=int(os.getenv("GRAM_THREADS", "1")), user_api="blas"):
        for start in range(0, n, 4096):
            block = matrix[:, start:start+4096].detach().double().numpy()
            gram = dsyrk(1.0, block, beta=1.0, c=gram, lower=1, overwrite_c=1)
            del block
        eigen = eigvalsh(gram, lower=True, driver="evd", overwrite_a=True)
    # Only clip the roundoff error expected for a positive semidefinite Gram matrix.
    if not np.all(np.isfinite(eigen)) or eigen[0] < -1e-10 * max(eigen[-1], 1e-300):
        raise ValueError(f"Invalid Gram spectrum [{eigen[0]}, {eigen[-1]}]")
    return np.maximum(eigen, 0)


def rows(key, meta, files, group, out):
    repo = meta["repo"]
    assert repo == MODELS[key]
    seen = set()
    with zipfile.ZipFile(out / "spectra.npz", "w", compression=zipfile.ZIP_DEFLATED,
                         compresslevel=3) as archive:
        for source, raw, tensor in tensors(repo, meta["sha"], files, metadata=meta):
            for name, role, matrix in projections(repo, raw, tensor):
                if name in seen:
                    raise RuntimeError(f"Duplicate projection {name}")
                seen.add(name)
                before = time.perf_counter()
                sid = "m%06d" % len(seen)
                row = dict(key=key, repo=repo, revision=meta["sha"], file=source, group=group,
                           spectrum=sid, matrix=name, role=role, rows=matrix.shape[0],
                           cols=matrix.shape[1], dtype=str(matrix.dtype))
                try:
                    x = spectrum(matrix)
                    with archive.open(sid + ".npy", "w") as f:
                        np.save(f, x, allow_pickle=False)
                    row["spectrum_sha256"] = hashlib.sha256(x.tobytes()).hexdigest()
                    row["lambda_max"] = x[-1]
                    row["trace"] = x.sum()
                    result = fit(x, matrix.shape)
                    row.update(result)
                    row.update(common(x, result))
                except Exception as exc:
                    row["error"] = f"{type(exc).__name__}: {exc}"[:300]
                    row.setdefault("ww_status", "error")
                    row.setdefault("slope_status", "error")
                    print("Error in", name, row["error"])
                row["seconds"] = round(time.perf_counter() - before, 4)
                if len(seen) == 1 or len(seen) % 10 == 0:
                    print(group, len(seen), name, row["seconds"], "s")
                yield row
                del matrix
            del tensor


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("lock", type=Path)
    p.add_argument("key", choices=MODELS)
    p.add_argument("start", type=int)
    p.add_argument("count", type=int)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    meta = json.loads(args.lock.read_text())[args.key]
    files = meta["files"][args.start:args.start+args.count]
    assert len(files) == args.count and args.count > 0 and args.start >= 0
    group = f"{args.key}-{args.start:02d}"
    out = args.output / group
    out.mkdir(parents=True, exist_ok=False)
    print("WeightWatcher", weightwatcher.__version__, "torch", torch.__version__, group)
    results = []
    try:
        results.extend(rows(args.key, meta, files, group, out))
    finally:
        if results:
            with (out / "fits.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in results for k in r)))
                writer.writeheader()
                writer.writerows(results)
    if not results or any("error" in r for r in results):
        raise RuntimeError("Missing matrices or processing errors. Inspect fits.csv")
    status = dict(key=args.key, files=files, n=len(results), version=weightwatcher.__version__,
                  ww_sha=os.getenv("WW_SHA"), source=os.getenv("GITHUB_SHA"),
                  run=os.getenv("GITHUB_RUN_ID"), attempt=os.getenv("GITHUB_RUN_ATTEMPT"))
    (out / "complete.json").write_text(json.dumps(status, indent=2) + "\n")
    print("Finished", group, len(results), "matrices")


if __name__ == "__main__":
    main()
