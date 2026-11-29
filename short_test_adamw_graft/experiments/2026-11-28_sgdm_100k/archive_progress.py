#!/usr/bin/env python3
"""Archive or restore one SGDM continuation seed without modifying source code.

Publication uses a separate sparse checkout. It never rebases the live training
checkout, force-pushes, or writes outside the explicitly selected results path.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import random
import re
import shutil
import subprocess
import tempfile
import time
import zipfile

ROOT = Path(__file__).resolve().parent
REPOSITORY = "CalculatedContent/rg_optimizers"
BRANCH = "shakespeare-sgdm-100k-20261128"
EXPERIMENT = "short_test_adamw_graft/experiments/2026-11-28_sgdm_100k"
COHORT = "shakespeare_sgdm_exact_20k_to_100k_20261128"
SEEDS = (1340, 1341, 1342, 1343, 1344)
MANIFEST = "archive_manifest.json"
ZIP_NAME = "checkpoint_latest.zip"
MAX_BLOB_BYTES = 95 * 1024 * 1024
MAX_CHECKPOINT_BYTES = 128 * 1024 * 1024


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, data):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def safe_relative(value):
    path = PurePosixPath(value)
    if (path.is_absolute() or not path.parts or any(p in ("", ".", "..", ".git") for p in path.parts)
            or str(path) != value):
        raise ValueError("Unsafe archive-relative path")
    return path


def github_identity():
    keys = ("GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT", "GITHUB_JOB", "GITHUB_SHA",
            "GITHUB_WORKFLOW", "GITHUB_REPOSITORY", "GITHUB_REF_NAME",
            "RUNNER_OS", "RUNNER_ARCH", "ImageOS", "ImageVersion")
    return {key: os.environ.get(key) for key in keys}


def require_github():
    if os.environ.get("GITHUB_ACTIONS") != "true":
        raise RuntimeError("Remote archive operations must run in GitHub Actions")
    if os.environ.get("GITHUB_REPOSITORY", "").lower() != REPOSITORY.lower():
        raise RuntimeError("Refusing to operate on a different repository")
    if os.environ.get("GITHUB_REF_NAME") != BRANCH:
        raise RuntimeError("Refusing to operate from a different experiment branch")


def checkpoint_step(checkpoint):
    progress = checkpoint.get("progress", {})
    step = progress.get("step", checkpoint.get("step"))
    if not isinstance(step, int) or not 20000 <= step <= 100000:
        raise ValueError("Checkpoint step is outside the authorized 20k-to-100k interval")
    return step


def seed_snapshot(seed):
    """Build one immutable local snapshot after the runner's atomic save."""
    import torch

    folder = ROOT / "runs" / f"seed_{seed}"
    required = ("result.json", "last.pt", "execution.json", "design.json", "resume_audit.json")
    if any(not (folder / name).is_file() or (folder / name).is_symlink() for name in required):
        raise ValueError("A required result, checkpoint, or provenance file is missing")
    result = read_json(folder / "result.json")
    if result.get("identity", {}).get("seed", result.get("seed")) != seed:
        raise ValueError("Result seed does not match the publication seed")
    if "seed" in result and result["seed"] != seed:
        raise ValueError("Top-level result seed differs from its identity")
    checkpoint_hash = sha256(folder / "last.pt")
    # This is a locally generated checkpoint from the already verified runner.
    checkpoint = torch.load(folder / "last.pt", map_location="cpu", weights_only=False)
    step = checkpoint_step(checkpoint)
    identity = checkpoint.get("identity", {})
    if "seed" in identity and identity["seed"] != seed:
        raise ValueError("Checkpoint identity has the wrong seed")
    if result.get("identity") != identity:
        raise ValueError("Result and checkpoint identities differ")
    if result.get("checkpoint_sha256", checkpoint_hash) != checkpoint_hash:
        raise ValueError("Result checkpoint checksum differs from last.pt")
    del checkpoint
    for key in ("step", "last_step", "current_step"):
        if key in result and result[key] != step:
            raise ValueError(f"Result {key} differs from the checkpoint step")
    history = result.get("history", [])
    if history and (max(row["step"] for row in history) > step):
        raise ValueError("Result history is newer than its checkpoint")
    if result.get("completed") and step != 100000:
        raise ValueError("A completed result must be at 100000 updates")

    archive = folder / ZIP_NAME
    temporary = archive.with_name(archive.name + ".tmp")
    info = zipfile.ZipInfo("last.pt", date_time=(1980, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o600 << 16
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as bundle:
        with bundle.open(info, "w", force_zip64=True) as destination, (folder / "last.pt").open("rb") as source:
            shutil.copyfileobj(source, destination, length=1024 * 1024)
    if sha256(folder / "last.pt") != checkpoint_hash:
        raise ValueError("Checkpoint changed while the archive snapshot was being made")
    if temporary.stat().st_size >= MAX_BLOB_BYTES:
        raise ValueError("Checkpoint ZIP exceeds the conservative Git blob limit")
    temporary.replace(archive)
    verify_checkpoint_zip(archive, checkpoint_hash)

    files = []
    for path in sorted(folder.rglob("*")):
        if path.is_symlink():
            raise ValueError("Seed outputs must not contain symlinks")
        if not path.is_file():
            continue
        relative = path.relative_to(folder).as_posix()
        if (relative in ("last.pt", MANIFEST) or path.name.endswith(".tmp")
                or any(part.startswith(".") for part in path.relative_to(folder).parts)):
            continue
        safe_relative(relative)
        if path.stat().st_size >= MAX_BLOB_BYTES:
            raise ValueError(f"Output file exceeds the conservative Git blob limit: {relative}")
        files.append({"path": relative, "bytes": path.stat().st_size, "sha256": sha256(path)})
    manifest = {
        "schema": 1, "cohort": COHORT, "repository": REPOSITORY, "branch": BRANCH,
        "seed": seed, "step": step, "completed": bool(result.get("completed")),
        "archived_at": utc(), "github": github_identity(),
        "checkpoint_file": "last.pt", "checkpoint_archive": ZIP_NAME,
        "checkpoint_sha256": checkpoint_hash,
        "design_sha256": sha256(folder / "design.json"), "files": files,
    }
    write_json(folder / MANIFEST, manifest)
    return folder, manifest


def verify_checkpoint_zip(path, expected_hash):
    with zipfile.ZipFile(path) as bundle:
        if bundle.namelist() != ["last.pt"]:
            raise ValueError("Checkpoint archive must contain exactly last.pt")
        member = bundle.getinfo("last.pt")
        if member.file_size > MAX_CHECKPOINT_BYTES:
            raise ValueError("Checkpoint exceeds the bounded uncompressed size")
        digest = hashlib.sha256()
        with bundle.open("last.pt") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected_hash:
            raise ValueError("Archived checkpoint checksum differs")


def verify_snapshot(folder, manifest, seed):
    if (manifest.get("schema") != 1 or manifest.get("cohort") != COHORT
            or manifest.get("repository") != REPOSITORY or manifest.get("branch") != BRANCH
            or manifest.get("seed") != seed or not 20000 <= manifest.get("step", -1) <= 100000):
        raise ValueError("Remote seed archive identity is invalid")
    files = manifest.get("files", [])
    names = [entry["path"] for entry in files]
    if len(names) != len(set(names)) or not {"result.json", "execution.json", "design.json", "resume_audit.json", ZIP_NAME}.issubset(names):
        raise ValueError("Remote archive has duplicate or missing required files")
    for entry in files:
        relative = safe_relative(entry["path"])
        path = folder / relative
        if (not path.is_file() or path.is_symlink() or path.stat().st_size != entry["bytes"]
                or sha256(path) != entry["sha256"]):
            raise ValueError(f"Archive file verification failed: {relative}")
    if sha256(folder / "design.json") != manifest["design_sha256"]:
        raise ValueError("Archived design checksum differs")
    verify_checkpoint_zip(folder / ZIP_NAME, manifest["checkpoint_sha256"])


def redact(text):
    text = re.sub(r"(https?://)[^/@\s]+:[^/@\s]+@", r"\1[redacted]@", text)
    return re.sub(r"(?i)(authorization:\s*\S+\s+)\S+", r"\1[redacted]", text)


def git(cwd, *args, env=None, check=True, input_text=None):
    process = subprocess.run(["git", *args], cwd=cwd, env=env, input=input_text,
                             capture_output=True, text=True)
    if check and process.returncode:
        raise RuntimeError(f"Git {args[0]} failed: {redact(process.stderr[-2500:])}")
    return process


@contextmanager
def publication_checkout(prefix):
    """Clone just the permitted results prefix using checkout's existing auth."""
    source_repo = Path(git(ROOT, "rev-parse", "--show-toplevel").stdout.strip())
    remote = git(source_repo, "remote", "get-url", "origin").stdout.strip()
    if remote.rstrip("/").removesuffix(".git").lower() != f"https://github.com/{REPOSITORY}".lower():
        raise RuntimeError("Refusing to publish through an unexpected repository remote")
    environment = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    # actions/checkout stores authentication in local Git configuration. Pass it
    # privately through environment configuration to the separate clean clone.
    authentication = git(source_repo, "config", "--get-regexp", r"^http\..*\.extraheader$", check=False)
    count = int(environment.get("GIT_CONFIG_COUNT", "0"))
    for line in authentication.stdout.splitlines():
        key, value = line.split(None, 1)
        environment[f"GIT_CONFIG_KEY_{count}"] = key
        environment[f"GIT_CONFIG_VALUE_{count}"] = value
        count += 1
    environment["GIT_CONFIG_COUNT"] = str(count)
    with tempfile.TemporaryDirectory(prefix="shakespeare-publish-", dir=os.environ.get("RUNNER_TEMP")) as temporary:
        checkout = Path(temporary) / "repo"
        git(source_repo, "clone", "--quiet", "--filter=blob:none", "--no-checkout",
            "--single-branch", "--branch", BRANCH, "--depth", "100", remote,
            str(checkout), env=environment)
        git(checkout, "sparse-checkout", "init", "--no-cone", env=environment)
        git(checkout, "sparse-checkout", "set", "--no-cone", "--stdin", env=environment,
            input_text=f"/{prefix}/\n")
        git(checkout, "reset", "--hard", "HEAD", env=environment)
        git(checkout, "config", "user.name", "github-actions[bot]", env=environment)
        git(checkout, "config", "user.email", "41898282+github-actions[bot]@users.noreply.github.com", env=environment)
        yield checkout, environment


def remote_manifest(checkout, environment, prefix):
    result = git(checkout, "show", f"origin/{BRANCH}:{prefix}/{MANIFEST}", env=environment, check=False)
    if result.returncode:
        return None
    return json.loads(result.stdout)


def check_progress_order(remote, local):
    if remote is None:
        return "advance"
    if (remote.get("cohort") != COHORT or remote.get("seed") != local["seed"]
            or remote.get("design_sha256") != local["design_sha256"]):
        raise RuntimeError("Existing remote result has a different seed or experiment design")
    if remote["step"] > local["step"]:
        raise RuntimeError("Refusing to overwrite newer remote progress")
    if remote["step"] == local["step"]:
        if remote["checkpoint_sha256"] != local["checkpoint_sha256"]:
            raise RuntimeError("Conflicting checkpoints exist at the same step; neither was overwritten")
        return "already_archived"
    return "advance"


def publish_snapshot(snapshot, prefix, file_names, message, seed_manifest=None):
    with publication_checkout(prefix) as (checkout, environment):
        if seed_manifest and check_progress_order(remote_manifest(checkout, environment, prefix), seed_manifest) == "already_archived":
            return {"status": "already_archived", "step": seed_manifest["step"]}
        destination = checkout / prefix
        for name in file_names:
            relative = safe_relative(name)
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(snapshot / relative, target)
        allowed = {f"{prefix}/{name}" for name in file_names}
        git(checkout, "add", "-f", "--", *sorted(allowed), env=environment)
        changed = set(git(checkout, "diff", "--cached", "--name-only", env=environment).stdout.splitlines())
        if not changed.issubset(allowed):
            raise RuntimeError("Staged changes escape the archive allowlist")
        if not changed:
            return {"status": "unchanged"}
        git(checkout, "commit", "-m", message + " [skip ci]", env=environment)
        for attempt in range(1, 13):
            git(checkout, "fetch", "--quiet", "--no-tags", "origin", BRANCH, env=environment)
            if seed_manifest and check_progress_order(remote_manifest(checkout, environment, prefix), seed_manifest) == "already_archived":
                return {"status": "already_archived", "step": seed_manifest["step"]}
            rebase = git(checkout, "rebase", f"origin/{BRANCH}", env=environment, check=False)
            if rebase.returncode:
                git(checkout, "rebase", "--abort", env=environment, check=False)
                raise RuntimeError("Archive rebase conflicted; local snapshot remains available for recovery")
            pushed = git(checkout, "push", "origin", f"HEAD:refs/heads/{BRANCH}", env=environment, check=False)
            if pushed.returncode == 0:
                return {"status": "published", "commit": git(checkout, "rev-parse", "HEAD", env=environment).stdout.strip()}
            if attempt < 12:
                time.sleep(min(12, 1 + attempt) + random.SystemRandom().uniform(0, 2))
        raise RuntimeError("Archive push retries exhausted; local snapshot remains available for recovery")


def restore_seed(seed):
    prefix = f"{EXPERIMENT}/runs/seed_{seed}"
    destination = ROOT / "runs" / f"seed_{seed}"
    with publication_checkout(prefix) as (checkout, environment):
        source = checkout / prefix
        manifest_path = source / MANIFEST
        if not manifest_path.exists():
            return {"status": "no_remote_seed_snapshot", "seed": seed}
        manifest = read_json(manifest_path)
        verify_snapshot(source, manifest, seed)
        destination.mkdir(parents=True, exist_ok=True)
        existing_checkpoint = destination / "last.pt"
        if existing_checkpoint.exists() and sha256(existing_checkpoint) != manifest["checkpoint_sha256"]:
            raise RuntimeError("Local checkpoint differs from remote snapshot; refusing to replace live progress")
        if (destination / MANIFEST).exists():
            local = read_json(destination / MANIFEST)
            if local.get("step", -1) > manifest["step"]:
                raise RuntimeError("Local snapshot is newer; refusing to restore older remote progress")
        for name in [entry["path"] for entry in manifest["files"]] + [MANIFEST]:
            relative = safe_relative(name)
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(target.name + ".restore.tmp")
            shutil.copy2(source / relative, temporary)
            temporary.replace(target)
        return {"status": "restored_verified_snapshot", "seed": seed, "step": manifest["step"],
                "checkpoint_archive": str(destination / ZIP_NAME), "checkpoint_sha256": manifest["checkpoint_sha256"]}


def publish_analysis():
    folder = ROOT / "analysis"
    if not folder.is_dir():
        raise ValueError("Analysis directory does not exist")
    paths = [path for path in sorted(folder.rglob("*"))
             if path.is_file() and not path.is_symlink() and not path.name.endswith(".tmp")
             and path.name != "analysis_archive_manifest.json"]
    if not paths:
        raise ValueError("Analysis directory has no generated files")
    files = []
    for path in paths:
        relative = path.relative_to(folder).as_posix()
        safe_relative(relative)
        if path.stat().st_size >= MAX_BLOB_BYTES:
            raise ValueError("Analysis file exceeds the conservative Git blob limit")
        files.append({"path": relative, "bytes": path.stat().st_size, "sha256": sha256(path)})
    write_json(folder / "analysis_archive_manifest.json", {"schema": 1, "cohort": COHORT,
                "archived_at": utc(), "github": github_identity(), "files": files})
    return publish_snapshot(folder, f"{EXPERIMENT}/analysis",
                            [entry["path"] for entry in files] + ["analysis_archive_manifest.json"],
                            "Archive Shakespeare SGDM 100k trajectory analysis")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--seed", type=int, choices=SEEDS)
    mode.add_argument("--analysis", action="store_true")
    parser.add_argument("--restore", action="store_true")
    parser.add_argument("--snapshot-only", action="store_true", help="Validate and package local files without remote operations")
    args = parser.parse_args()
    if (args.restore or args.snapshot_only) and args.analysis:
        parser.error("--restore and --snapshot-only require --seed")
    if args.restore and args.snapshot_only:
        parser.error("Choose restore or snapshot-only, not both")
    if not args.snapshot_only:
        require_github()
    if args.restore:
        outcome = restore_seed(args.seed)
    elif args.analysis:
        outcome = publish_analysis()
    else:
        folder, manifest = seed_snapshot(args.seed)
        verify_snapshot(folder, manifest, args.seed)
        if args.snapshot_only:
            outcome = {"status": "local_snapshot_verified", "seed": args.seed, "step": manifest["step"]}
        else:
            outcome = publish_snapshot(folder, f"{EXPERIMENT}/runs/seed_{args.seed}",
                        [entry["path"] for entry in manifest["files"]] + [MANIFEST],
                        f"Archive Shakespeare SGDM seed {args.seed} through {manifest['step']} updates",
                        seed_manifest=manifest)
            outcome.update(seed=args.seed, step=manifest["step"])
    print(json.dumps(outcome, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
