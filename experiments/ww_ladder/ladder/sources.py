"""Hugging Face inventory and SHA-pinned loading for the two checkpoint ladders.

Only files from the exact pinned commit are loaded. No Transformers remote code,
git checkout, generic pickle loader, persistent model cache or accelerator needed.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
import time
from urllib.parse import urlparse



REPOS = tuple(f"allenai/DataDecide-fineweb-pro-{n}M" for n in (10,20,60,90,150)) + tuple(
    f"EleutherAI/pythia-{n}m" for n in (14,31,70,160,410)
)
_ROOT = "https://huggingface.co"
_STEP = re.compile(r"step(\d+)(?:-seed-([a-zA-Z0-9_-]+))?")
_WEIGHTS = ("model.safetensors", "pytorch_model.bin")


def _check(repo, sha=None):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+/[a-zA-Z0-9_.-]+", repo) or ".." in repo:
        raise ValueError("Invalid model identifier")
    if sha is not None and not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise ValueError(f"Expected an immutable Git commit for {repo}")


def _request(url, read):
    """Retry transport errors and HUB rate limiting without logging signed URLs."""
    import requests
    if urlparse(url).netloc != "huggingface.co" or not url.startswith(_ROOT + "/"):
        raise ValueError("Unexpected Hub URL")
    headers = {"User-Agent": "weightwatcher-ladder/1.0", "Accept-Encoding": "identity"}
    if os.getenv("HF_TOKEN"):
        headers["Authorization"] = "Bearer " + os.environ["HF_TOKEN"]
    for attempt in range(6):
        wait = 0
        try:
            with requests.get(url, timeout=(15, 150), stream=True, headers=headers) as resp:
                status = resp.status_code
                if status == 200:
                    return read(resp)
                if status not in (403, 408, 425, 429) and not 500 <= status < 600:
                    raise RuntimeError(f"HTTP {status} from {url}")
                why = f"HTTP {status}"
                if status == 429:
                    delay = resp.headers.get("Retry-After", "")
                    window = re.search(r'\bt=(\d+)', resp.headers.get("RateLimit", ""))
                    wait = int(delay) if delay.isdecimal() else (int(window[1]) if window else 60)
        except (requests.RequestException, OSError, ValueError) as exc:
            why = type(exc).__name__
        if attempt == 5:
            raise RuntimeError(f"Hub request failed after 6 attempts ({why}): {url}")
        delay = max(wait, 2 ** attempt) + random.random() * 3
        print(f"{why}, retrying {url} in {delay:.1f}s", file=sys.stderr, flush=True)
        time.sleep(delay)


def _json(url):
    return _request(url, lambda r: (r.json(), r.links.get("next", {}).get("url")))


def _metadata(repo, sha):
    _check(repo, sha)
    meta, _ = _json(f"{_ROOT}/api/models/{repo}/revision/{sha}?blobs=true")
    if meta["sha"] != sha:
        raise ValueError(f"Unpinned Hub response for {repo}@{sha}")
    return {f["rfilename"]: f for f in meta["siblings"]}


def _same_weights(a, b):
    # Some NeoX step branches carry FP32 safetensors and FP16 PyTorch exports.
    # Their main and step143000 PyTorch blobs are identical, even if the exports differ.
    for filename in _WEIGHTS:
        one = a.get(filename, {}).get("lfs", {}).get("sha256")
        two = b.get(filename, {}).get("lfs", {}).get("sha256")
        if one and one == two:
            return {"file": filename, "sha256": one}
    return None


def _inventory(repo, refs):
    """Normalize Hub refs and deduplicate main only when backed by evidence."""
    records = {}
    main_sha = None
    seen = {}
    for ref in refs:
        sha, name = ref["targetCommit"], ref["name"]
        _check(repo, sha)
        if name in seen:
            if seen[name] != sha:
                raise ValueError(f"Conflicting refs for {repo}@{name}")
            continue
        seen[name] = sha
        if name == "main":
            main_sha = sha
            continue
        step = _STEP.fullmatch(name)
        if not step:
            raise ValueError(f"Review unrecognized ref {repo}@{name} before changing coverage")
        key = (step[2] or "default", int(step[1]))
        if key in records:
            raise ValueError(f"Ambiguous seed/step for {repo}@{name}")
        records[key] = dict(repo=repo, revision=name, sha=sha, seed=key[0], step=key[1])
    if main_sha:
        # Usually a separate commit changing the model card but not the data.
        default = [r for r in records.values() if r["seed"] == "default"]
        endpoint = max(default, key=lambda r:r["step"], default=None)
        match = next((r for r in records.values() if r["sha"] == main_sha), None)
        evidence = {}
        if not match and endpoint:
            evidence = _same_weights(_metadata(repo, main_sha), _metadata(repo, endpoint["sha"]))
            if evidence:
                match = endpoint
        if match:
            match["aliases"] = [dict(revision="main", sha=main_sha, **evidence)]
        else:
            # Preserve an additional main checkpoint but never invent its training step.
            records[("main", -1)] = dict(repo=repo, revision="main", sha=main_sha, seed="main", step=-1)
    if not records:
        raise ValueError(f"Empty inventory for {repo}")
    return [records[key] for key in sorted(records)]


def discover(repo):
    """List every named step for a single model. Aliases record their own commit."""
    _check(repo)
    refs, url = [], f"{_ROOT}/api/models/{repo}/refs"
    while url:
        page, url = _json(url)
        refs.extend(page["branches"])
        refs.extend(page.get("tags", ()))
    return _inventory(repo, refs)


def write_manifest(rows, path):
    Path(path).write_text("[\n" + ",\n".join(json.dumps(r, separators=(",",":")) for r in rows)
                          + "\n]\n", encoding="utf-8")


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _fetch(repo, sha, destination, spec):
    filename = spec["rfilename"]
    if filename not in ("config.json", *_WEIGHTS):
        raise ValueError(f"Unexpected file {filename!r}")
    target = destination / filename
    expected = spec.get("lfs", {}).get("sha256")
    size = spec["size"]
    if filename != "config.json" and not expected:
        raise ValueError(f"No weight SHA-256 for {repo}@{sha}")
    info = {"filename": filename, "bytes": size, "blob_id": spec.get("blobId")}
    if expected and target.is_file() and target.stat().st_size == size and _digest(target) == expected:
        return target, {**info, "sha256": expected}
    url = f"{_ROOT}/{repo}/resolve/{sha}/{filename}"

    def receive(resp):
        if resp.headers.get("X-Repo-Commit", sha) != sha:
            raise ValueError("Unexpected commit in Hub response")
        tmp = target.with_suffix(target.suffix + ".part")
        digest = hashlib.sha256()
        try:
            with tmp.open("wb") as stream:
                for chunk in resp.iter_content(chunk_size=2**20):
                    stream.write(chunk)
                    digest.update(chunk)
                    if stream.tell() > size:
                        raise ValueError("Download exceeds Hub size")
                if stream.tell() != size:
                    raise ValueError("Incomplete Hub response")
            actual = digest.hexdigest()
            if expected and actual != expected:
                raise ValueError("Checkpoint SHA-256 mismatch")
            if filename == "config.json" and spec.get("blobId") and not expected:
                # Git's content identifier for a non-LFS config.
                prefix = f"blob {size}\0".encode()
                if hashlib.sha1(prefix + tmp.read_bytes(), usedforsecurity=False).hexdigest() != spec["blobId"]:
                    raise ValueError("Config blob mismatch")
            tmp.replace(target)
            return target, {**info, "sha256": actual}
        finally:
            tmp.unlink(missing_ok=True)
    return _request(url, receive)


def load_checkpoint(record, directory):
    """Return plain config and CPU tensors. Append file provenance to record.

    All ten chosen repositories use single-file, unsharded checkpoints. Fail on
    unfamiliar formats rather than risk evaluating only part of a checkpoint.
    """
    import torch
    from safetensors.torch import load_file

    repo, sha = record["repo"], record["sha"]
    files = _metadata(repo, sha)
    filename = next((name for name in _WEIGHTS if name in files), None)
    if not filename or "config.json" not in files:
        raise FileNotFoundError(f"Missing single-file weights or config for {repo}@{sha}")
    destination = Path(directory)
    destination.mkdir(parents=True, exist_ok=True)
    config_file, cfg_source = _fetch(repo, sha, destination, files["config.json"])
    config = json.loads(config_file.read_text(encoding="utf-8"))
    path, weight_source = _fetch(repo, sha, destination, files[filename])
    record["files"] = [cfg_source, weight_source]
    if filename == "model.safetensors":
        # A safetensors CPU mapping remains valid after unlink on Linux.
        state = load_file(str(path), device="cpu")
    else:
        if tuple(map(int, torch.__version__.split(".")[:2])) < (2, 6):
            raise RuntimeError("PyTorch >=2.6 required for weights-only fallback")
        state = torch.load(path, map_location="cpu", weights_only=True)
    if (not isinstance(state, dict) or not state or
            not all(isinstance(k, str) and torch.is_tensor(v) for k,v in state.items())):
        raise ValueError(f"Invalid tensor state for {repo}@{sha}")
    return config, state


if __name__ == "__main__":
    write_manifest([r for repo in REPOS for r in discover(repo)], Path(__file__).with_name("checkpoints.json"))
