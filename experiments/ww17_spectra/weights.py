"""Public Hugging Face checkpoints. Resolve a commit, stream one shard at a time.

No model code is imported. Files live only in a job-local temporary directory.
"""
import hashlib
from pathlib import Path
import re
import shutil
import tempfile
import time
from urllib.parse import quote
import zipfile

import requests

HUB = "https://huggingface.co"
DIT = {"facebook/DiT-XL-2-256", "facebook/DiT-XL-2-512"}
CHUNK = 4 << 20


def _weights(repo, names):
    """Take one format and one copy. Check every part of a split checkpoint."""
    prefix = "transformer/" if repo in DIT else ""
    for stem, suffix in [
        ("diffusion_pytorch_model" if prefix else "model", ".safetensors"),
        ("model.safetensors", ".safetensors"),
        ("diffusion_pytorch_model" if prefix else "pytorch_model", ".bin"),
    ]:
        base = prefix + stem
        if base + suffix in names:
            return [base + suffix]
        pattern = re.compile(re.escape(base) + r"-(\d+)-of-(\d+)" + re.escape(suffix))
        parts = sorted((int(m[1]), int(m[2]), name)
                       for name in names if (m := pattern.fullmatch(name)))
        if parts:
            if any(i != n or total != len(parts)
                   for n, (i, total, _) in enumerate(parts, 1)):
                raise ValueError(f"{repo}: incomplete {suffix} shard set")
            return [name for i, total, name in parts]
    raise ValueError(f"{repo}: no supported weight files in {prefix or 'root'}")


def _fetch(url, consume, label, partial=None):
    """Resume an interrupted stream. Never log signed CDN redirect URLs."""
    for attempt in range(6):
        start = partial.stat().st_size if partial and partial.exists() else 0
        headers = {"Accept-Encoding": "identity"}
        if start:
            headers["Range"] = f"bytes={start}-"
        try:
            with requests.get(url, headers=headers, timeout=(30, 150), stream=True) as r:
                r.raise_for_status()
                if r.status_code == 206:
                    if not r.headers.get("Content-Range", "").startswith(f"bytes {start}-"):
                        raise requests.RequestException("incorrect range")
                    return consume(r, "ab")
                if r.status_code != 200:
                    raise requests.RequestException("unexpected status")
                return consume(r, "wb")  # server ignored Range, restart
        except requests.RequestException as exc:
            status = exc.response.status_code if exc.response is not None else None
            reason = f"HTTP {status}" if status else type(exc).__name__
            if attempt == 5 or status in (400, 401, 404):
                raise RuntimeError(f"{label}: {reason}") from None
            if status == 416 and partial:
                partial.unlink(missing_ok=True)
            wait = 5 * 2**attempt
            if status == 429:
                delay = exc.response.headers.get("Retry-After", "")
                wait = max(wait, int(delay) if delay.isdecimal() else 65)
            print(f"{label}: {reason}, retry in {wait}s", flush=True)
            time.sleep(wait)


def resolve(repo, revision="main"):
    """Return a JSON-serializable manifest pinned to a single Hub commit."""
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo) or ".." in repo:
        raise ValueError(f"invalid public repository name: {repo}")
    url = f"{HUB}/api/models/{repo}/revision/{quote(revision, safe='')}?blobs=true"
    info = _fetch(url, lambda r, mode: r.json(), repo)
    sha = info["sha"]
    if not re.fullmatch("[0-9a-f]{40}", sha):
        raise ValueError(f"{repo}: missing commit hash")
    entries = {f["rfilename"]: f for f in info["siblings"]}
    files = _weights(repo, entries)
    sizes, digests = {}, {}
    for name in files:
        f = entries[name]
        lfs = f.get("lfs") or {}
        sizes[name] = int(f.get("size") or lfs.get("size") or 0)
        digest = lfs.get("sha256") or lfs.get("oid")
        if digest and re.fullmatch("[a-f0-9]{64}", digest):
            digests[name] = digest
    return {"sha": sha, "files": files, "sizes": sizes, "sha256": digests}


def _download(repo, sha, name, path, size, digest):
    if size and shutil.disk_usage(path.parent).free < size + 256 * 1024**2:
        raise OSError(f"{name}: need {size} free bytes plus 256 MiB buffer")

    def save(response, mode):
        with path.open(mode) as f:
            for block in response.iter_content(CHUNK):
                f.write(block)
        if size and path.stat().st_size != size:
            raise requests.RequestException("incomplete download")
        if digest:
            with path.open("rb") as f:
                actual = hashlib.file_digest(f, "sha256").hexdigest()
            if actual != digest:
                path.unlink()
                raise requests.RequestException("invalid SHA256")

    print(f"{repo}@{sha} {name} ({size} bytes)", flush=True)
    _fetch(f"{HUB}/{repo}/resolve/{sha}/{name}?download=true", save, name, path)


def _matrices(path):
    if path.suffix == ".safetensors":
        from safetensors import safe_open
        with safe_open(str(path), framework="pt", device="cpu") as f:
            for key in f.keys():
                shape = f.get_slice(key).get_shape()
                if len(shape)==2:
                    yield key, f.get_tensor(key)
                elif len(shape)==3 and '.mlp.experts.' in key:
                    # Preserve each expert and split gate/up along the output axis.
                    packed = f.get_tensor(key)
                    for i,expert in enumerate(packed.unbind(0)):
                        if key.endswith('gate_up_proj'):
                            if expert.shape[0]%2:
                                raise ValueError(f'Unexpected gate/up layout {key} {shape}')
                            for label,t in zip(('gate','up'), expert.chunk(2,dim=0)):
                                yield f'{key}.{i}.{label}',t
                        elif key.endswith('down_proj'):
                            yield f'{key}.{i}.down',expert
                        else:
                            raise ValueError(f'Unexpected expert layout {key} {shape}')
                    del packed
    else:
        import torch
        state = torch.load(path, map_location="cpu", weights_only=True,
                           mmap=zipfile.is_zipfile(path))
        for key, w in state.get("state_dict", state).items():
            if isinstance(w, torch.Tensor) and w.ndim == 2:
                yield key, w


def tensors(repo, sha, files, metadata=None):
    """Yield (filename, name, matrix) without caching a full model in RAM."""
    meta = metadata if metadata is not None else resolve(repo, sha)
    if meta["sha"] != sha or not re.fullmatch("[0-9a-f]{40}", sha):
        raise ValueError(f"{repo}: expected pinned commit {sha}")
    for name in files:
        if name not in meta["files"]:
            raise ValueError(f"unexpected shard {name}")
        with tempfile.TemporaryDirectory(prefix="ww-shard-") as td:
            path = Path(td) / Path(name).name
            _download(repo, sha, name, path, meta["sizes"][name], meta["sha256"].get(name))
            count = 0
            for key, matrix in _matrices(path):
                count += 1
                yield name, key, matrix
                del matrix
            if not count:
                raise ValueError(f"{name}: no matrices in checkpoint")
