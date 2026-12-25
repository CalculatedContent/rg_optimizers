"""Resolve pretraining checkpoints before looking at scores, then fetch only pinned data."""
import hashlib
import os
import re
import time
from pathlib import Path

import requests

BASE = "https://huggingface.co"
WEIGHTS = ("model.safetensors", "pytorch_model.bin")
TOK = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json")
ALLOW = set(WEIGHTS + TOK + ("config.json",))
SHA = re.compile("[0-9a-f]{40}")
SHA256 = re.compile("[0-9a-f]{64}")


def _request(url, read):
    # Retry transient failures and failed integrity checks from interrupted transfers.
    for attempt in range(5):
        try:
            with requests.get(url, timeout=(15, 120), stream=True,
                              headers={"User-Agent": "weightwatcher-pretraining/1.0"}) as resp:
                resp.raise_for_status()
                return read(resp)
        except (requests.RequestException, ValueError, IOError) as exc:
            status = getattr(getattr(exc, "response", None), "status_code", 0)
            if attempt == 4 or status in (400, 401, 404):
                raise
            retry = getattr(getattr(exc, "response", None), "headers", {}).get("Retry-After", "")
            time.sleep(min(90, int(retry)) if retry.isdigit() else 2 ** (1 + attempt))


def _api(repo, suffix):
    return _request(f"{BASE}/api/models/{repo}/{suffix}", lambda r: r.json())


def _snapshot(repo, sha):
    if not SHA.fullmatch(sha):
        raise ValueError(f"Invalid ref commit {sha}")
    # Hub tree entries contain the actual object SHA-256 for LFS/Xet weights and
    # Git blob ids for ordinary small files. No repo code is fetched.
    tree = _api(repo, f"tree/{sha}")
    files = {}
    for x in tree:
        name = x["path"]
        if name not in ALLOW or x["type"] != "file":
            continue
        lfs = x.get("lfs") or {}
        digest = lfs.get("oid", lfs.get("sha256", "")).removeprefix("sha256:")
        if lfs and not SHA256.fullmatch(digest):
            raise ValueError(f"Bad LFS digest {repo}@{sha}/{name}")
        if not lfs and not SHA.fullmatch(x["oid"]):
            raise ValueError(f"Bad Git blob id {repo}@{sha}/{name}")
        files[name] = dict(sha=sha, size=int(lfs.get("size", x["size"])),
                           sha256=digest, blob=x["oid"])
    return files


def _choose(steps):
    # Distinct nearest checkpoints to each decile, reserving room for later targets.
    xs = sorted(steps)
    if len(xs) <= 10:
        return xs
    first = 0
    out = []
    for i in range(1, 11):
        j = min(range(first, len(xs) - (10 - i)), key=lambda j: abs(10 * xs[j] - i * xs[-1]))
        out.append(xs[j])
        first = j + 1
    return out


def resolve(repo, family):
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo) or family not in ("ettin", "pythia"):
        raise ValueError("Bad repository or family")
    refs = _api(repo, "refs")
    steps = {}
    main = None
    for entry in refs.get("branches", []) + refs.get("tags", []):
        tag = entry["name"]
        commit = entry.get("targetCommit") or entry.get("target_commit")
        if tag == "main":
            main = commit
        match = re.fullmatch(r"step[-_]?(\d+)", tag)
        if not match or not int(match[1]):
            continue
        step = int(match[1])
        if step in steps and steps[step][1] != commit:
            raise ValueError(f"Ambiguous step {repo} {step}")
        steps[step] = (tag, commit)
    if not steps:
        raise ValueError(f"No positive step refs in {repo}")
    rows, fallback = [], None
    for step in _choose(steps):
        tag, sha = steps[step]
        tree = _snapshot(repo, sha)
        weight = next((name for name in WEIGHTS if name in tree), None)
        if not weight or not tree[weight]["sha256"]:
            raise ValueError(f"No single pinned LFS weight for {repo}@{tag}")
        if "tokenizer.json" not in tree or "config.json" not in tree:
            if fallback is None:
                fallback = _snapshot(repo, main)
        config = tree if "config.json" in tree else fallback
        tokenizer = tree if "tokenizer.json" in tree else fallback
        files = {"config.json": config["config.json"]}
        files.update({k: tokenizer[k] for k in TOK if k in tokenizer})
        files[weight] = tree[weight]
        rows.append(dict(repo=repo, family=family, step=step, tag=tag, sha=sha,
                         available=len(steps), weight=weight, weight_sha256=files[weight]["sha256"],
                         config_sha=files["config.json"]["sha"], token_sha=files["tokenizer.json"]["sha"],
                         files=files))
    return rows


def download(row, path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    repo = row["repo"]
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo):
        raise ValueError("Bad repository")
    weight = row["weight"]
    if weight not in WEIGHTS or row["files"][weight]["sha"] != row["sha"] or (
        row["files"][weight]["sha256"] != row["weight_sha256"] or
        not SHA256.fullmatch(row["weight_sha256"])
    ):
        raise ValueError("Inconsistent pinned weights")
    for name, info in row["files"].items():
        sha, size = info["sha"], info["size"]
        if name not in ALLOW or not SHA.fullmatch(sha) or size <= 0:
            raise ValueError("Bad pinned metadata")
        target = path / name
        tmp = path / (name + ".part")

        def store(resp):
            git = hashlib.sha1(f"blob {size}\0".encode(), usedforsecurity=False)
            sha256 = hashlib.sha256()
            count = 0
            with tmp.open("wb") as f:
                for chunk in resp.iter_content(1024 * 1024):
                    count += len(chunk)
                    if count > size:
                        raise IOError(f"Excess bytes in {name}")
                    f.write(chunk)
                    sha256.update(chunk)
                    git.update(chunk)
            actual = sha256.hexdigest() if info["sha256"] else git.hexdigest()
            if count != size or actual != (info["sha256"] or info["blob"]):
                raise IOError(f"Integrity check failed for {repo}@{sha}/{name}")
            os.replace(tmp, target)

        try:
            _request(f"{BASE}/{repo}/resolve/{sha}/{name}?download=true", store)
        finally:
            tmp.unlink(missing_ok=True)
    return path
