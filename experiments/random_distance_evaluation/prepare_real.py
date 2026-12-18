"""Build a raw, trained weight panel from pinned rg_optimizers artifacts.

Requires Python >= 3.11, NumPy >= 2, torch >= 2.6 (CPU is enough), and
GITHUB_TOKEN with actions:read for CalculatedContent/rg_optimizers.
Run: python prepare_real.py --out real.npz [--cache /path/to/artifact-zips]
Cached archives are named <artifact_id>.zip. The sidecar real.json records
each source and matrix. Keep the cache or output NPZ past artifact expiration.

The primary panel keeps each native packed QKV weight intact. --split-qkv
replaces the 56 packed projections with 168 Q, K, V projections. Use the
second panel separately to avoid counting the same parameters twice.
"""
import argparse
from collections import Counter
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time
from urllib.request import Request, urlopen
from zipfile import ZipFile

import numpy as np
import torch

REPO = "CalculatedContent/rg_optimizers"
# Workflow run ID, Actions artifact ID, artifact name, published SHA-256.
SOURCES = [
    (48641196478, 16453828565, "setol-LR-1", "d0d6ec6a676509ee97bce1f8907f578728d305d42d5679a43f3f1d051e7ebb08"),
    (48641196478, 16454061949, "setol-LR-2", "dcb6679e4f73075f3f512338ba13a902389c698ec419a473f368c24838015995"),
    (48641196478, 16454201748, "setol-LR-4", "aa6d7fb0a126559c3592ade9ff25f8bd38cbc3fa1bf0ca0c7514d81d64e86d4a"),
    (48641196478, 16453258137, "setol-LR-8", "c492b8363cb73ed09fbed98a9a6e51315d0f3f962292eb9b86f7083e34467f48"),
    (48641196478, 16454066605, "setol-LR-16", "d1b9803cf62d6ffb2bd8ee7906b9efa46dd3b6bd7f441cba4f213f318ff5bc2d"),
    (48641196478, 16452838159, "setol-LR-32", "38e7afd9234ab736dce78cf27577559e90ca5a4ff07ebaff43291d1b501c594b"),
    (48641625757, 16453657998, "sgdm-five", "7db337836f737f08d5b1c13ccd35e766062385d0f9bc5803fee827317683bb93"),
    (45393623223, 14921440447, "adamw-seed-1340", "c71f5d35cf63713fc05f025dfa433537fd9dbbf57fd40668118cd4b45b0310d8"),
    (45393623223, 14921465725, "adamw-seed-1341", "e9cb076a4bda12bade5a25753cf5cd111c6bdf542af30833a67458dc4b0dc430"),
    (45393623223, 14922391582, "adamw-seed-1342", "3085411872f419119c56067f9cfe53ebc3a1f0a2b6180978c55056338a78e8a9"),
    (45393623223, 14921301124, "adamw-seed-1343", "457f62a37acc9c18c9c90b538088a0c148e8ba3367e23acf3bcb6fae3a00b83c"),
    (45393623223, 14919784969, "adamw-seed-1344", "37cd12c282f7469be118cbbf3726932c833c2755e6de85133a6852f6086b1763"),
    (48003391297, 16168360253, "muon-long-control-segment2", "affc1acd8538030a13985d367fb77b94ba21afedbc5b704dcfa525b9d96463c8"),
    (43711325491, 14161518692, "Fashion-Clean-Seed31005", "3411f5041c9466e60bea64b32b6479b4822a6c5cdeb45274d3624234eb7856a5"),
]
EXPECTED = {"setol": 60, "shakespeare_sgdm": 90, "shakespeare_adamw": 90,
            "shakespeare_muon": 72, "fashion": 48}
EXPECTED_SPLIT = {**EXPECTED, "shakespeare_sgdm": 130,
                  "shakespeare_adamw": 130, "shakespeare_muon": 104}


def archive(cache, artifact_id, digest):
    path = cache / f"{artifact_id}.zip"
    if not path.exists():
        req = Request(f"https://api.github.com/repos/{REPO}/actions/artifacts/{artifact_id}/zip")
        # Never forward the bearer credential to the blob host on redirect.
        req.add_unredirected_header("Authorization", "Bearer " + os.environ["GITHUB_TOKEN"])
        tmp = path.with_suffix(".part")
        for attempt in range(3):
            try:
                with urlopen(req, timeout=120) as response, tmp.open("wb") as out:
                    shutil.copyfileobj(response, out, length=1 << 20)
                break
            except OSError:
                tmp.unlink(missing_ok=True)
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)
        check = tmp
    else:
        check = path
    with check.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"Artifact {artifact_id} SHA-256 mismatch")
    if check != path:
        check.replace(path)
    return ZipFile(path)


def selected(name, z):
    """Frozen selection by design and checkpoint index, independent of fits."""
    if name.startswith("setol-"):
        code = name.split("-")[-1]
        for seed in range(5):
            path = f"LR_{code}/seed_{seed}/final.npz"
            yield "setol", f"lr{code}_seed{seed}_final", path, z.read(path)
    elif name == "sgdm-five":
        for seed in range(1340, 1345):
            path = f"seed_{seed}/final.npz"
            yield "shakespeare_sgdm", f"seed{seed}_final", path, z.read(path)
    elif name.startswith("adamw-"):
        seed = name.split("-")[-1]
        with ZipFile(BytesIO(z.read("checkpoints.zip"))) as inner:
            path = "checkpoint_20000.pt"
            yield "shakespeare_adamw", f"seed{seed}_step20000", "checkpoints.zip/" + path, inner.read(path)
    elif name == "muon-long-control-segment2":
        for step in (5000, 20000, 100000, 540000):
            path = f"weights/step_{step:06d}.pt"
            yield "shakespeare_muon", f"seed1340_control_step{step}", path, z.read(path)
    elif name == "Fashion-Clean-Seed31005":
        nested = "Fashion_Clean_Restart_Seed_31005.zip"
        with ZipFile(BytesIO(z.read(nested))) as inner:
            for path in sorted(inner.namelist()):
                if path.startswith("runs/") and path.endswith("/seed_31005/final.pt"):
                    _, setting, arm, _, _ = path.split("/")
                    yield "fashion", f"seed31005_{setting}_{arm}_final", nested + "/" + path, inner.read(path)
    else:
        raise ValueError(name)


def load_state(family, data):
    if family in ("setol", "shakespeare_sgdm"):
        with np.load(BytesIO(data), allow_pickle=False) as state:
            meta = ({k: state[k].item() for k in ("seed", "epoch", "lr")}
                    if family == "setol" else {})
            return {k: state[k] for k in state if k.endswith(".weight")}, meta
    # The hash-pinned AdamW checkpoint includes NumPy's uint32 RNG state.
    extra = [np._core.multiarray._reconstruct, np.ndarray, np.dtype, np.dtypes.UInt32DType]
    with torch.serialization.safe_globals(extra if family == "shakespeare_adamw" else []):
        payload = torch.load(BytesIO(data), map_location="cpu", weights_only=True)
    if family == "fashion":
        meta = dict(payload["spec"], epoch=payload["epoch"])
    elif family == "shakespeare_adamw":
        meta = dict(seed=payload["identity"]["seed"], step=payload["progress"]["step"])
    else:
        meta = {}
    state = payload.get("model", payload)
    return {k: t.detach().numpy() for k, t in state.items() if k.endswith(".weight")}, meta


def split_projections(state):
    """nanoGPT packs Q, K and V in this order on the output axis."""
    for name in list(state):
        if name.endswith(".attn.c_attn.weight"):
            packed = state.pop(name)
            if packed.shape != (384, 128):
                raise ValueError(f"Unexpected QKV dimensions: {packed.shape}")
            for role, w in zip("QKV", np.split(packed, 3, axis=0)):
                state[name.removesuffix(".weight") + f".{role}.weight"] = w


def prepare(out, cache, split_qkv=False):
    cache.mkdir(parents=True, exist_ok=True)
    panel, counts = {}, Counter()
    manifest = {"repository": REPO, "split_qkv": split_qkv,
                "sources": [], "checkpoints": {}, "matrices": {}}
    for run, artifact_id, name, digest in SOURCES:
        print(f"Reading {name} ({artifact_id})", flush=True)
        manifest["sources"].append(dict(run_id=run, artifact_id=artifact_id, name=name, sha256=digest))
        with archive(cache, artifact_id, digest) as z:
            for family, label, path, data in selected(name, z):
                checkpoint = f"{family}/{label}"
                state, meta = load_state(family, data)
                manifest["checkpoints"][checkpoint] = dict(artifact_id=artifact_id, path=path,
                    sha256=hashlib.sha256(data).hexdigest(), **meta)
                if "lm_head.weight" in state:
                    np.testing.assert_array_equal(state.pop("lm_head.weight"), state["transformer.wte.weight"])
                if split_qkv:
                    split_projections(state)
                for layer, w in sorted(state.items()):
                    if w.ndim != 2:
                        continue
                    m, n = sorted(w.shape)
                    if m < 60 or n > 6000 or n > 10 * m:
                        continue
                    key = f"{checkpoint}/{layer}"
                    if key in panel or w.dtype != np.float32 or not np.isfinite(w).all():
                        raise ValueError(f"Duplicate key or invalid weights: {key}")
                    panel[key] = np.ascontiguousarray(w)
                    counts[family] += 1
                    manifest["matrices"][key] = dict(shape=w.shape, dtype=str(w.dtype),
                        sha256=hashlib.sha256(panel[key].tobytes()).hexdigest())
    if counts != (EXPECTED_SPLIT if split_qkv else EXPECTED):
        raise ValueError(f"Unexpected matrix counts: {counts}")
    manifest["counts"] = dict(counts)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **panel)
    out.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {len(panel)} trained matrices from {len(manifest['checkpoints'])} checkpoints to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("real.npz"))
    parser.add_argument("--cache", type=Path, help="Keep verified artifact ZIPs for offline reuse")
    parser.add_argument("--split-qkv", action="store_true", help="Use individual Q/K/V projections")
    args = parser.parse_args()
    if args.out.suffix != ".npz":
        parser.error("--out must end in .npz")
    torch.set_num_threads(1)
    with TemporaryDirectory() as tmp:
        prepare(args.out, args.cache or Path(tmp), args.split_qkv)
