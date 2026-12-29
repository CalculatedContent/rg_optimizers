"""Prepare Karpathy's TinyStories archive with the original Llama tokenizer."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile

import numpy as np
import sentencepiece as spm


ARCHIVE = "TinyStories_all_data.tar.gz"
REV = "bb321881cfa819651b9ad3cdce1b1372688eeec8"
DATA_URL = f"https://huggingface.co/datasets/roneneldan/TinyStories/resolve/{REV}/{ARCHIVE}"
ARCHIVE_SHA = "26cf7605aca15bc4ea6fa637256400d9d01317b28ed296172b2d1dd160cd7699"
TOKENIZER_URL = ("https://raw.githubusercontent.com/karpathy/llama2.c/"
                 "350e04fe35433e6d2941dce5a1f53308f87058eb/tokenizer.model")
TOKENIZER_SHA = "9e556afd44213b6bd1be2b850ebbbd98f5481437a8021afaf58ee7fb1818d347"
PROTOCOL = {"schema": 1, "archive_sha256": ARCHIVE_SHA, "tokenizer_sha256": TOKENIZER_SHA,
            "vocab_size": 32000, "dtype": "<u2",
            "split_rule": "first sorted upstream shard split at story midpoint into val/test; other shards train"}


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def download(path, url, expected):
    if path.is_file() and digest(path) == expected:
        return
    part = path.with_suffix(path.suffix + ".part")
    subprocess.run(["curl", "--fail", "--location", "--retry", "3", "--silent",
                    "--show-error", "--output", str(part), url], check=True)
    if digest(part) != expected:
        raise ValueError(f"Source checksum mismatch for {url}")
    os.replace(part, path)


def encode_shard(records, encoder, dest):
    if len(records) < 2:
        raise ValueError("A TinyStories shard needs at least two stories")
    midpoint = len(records) // 2
    with dest.open("wb") as out:
        for start, stop in ((0, midpoint), (midpoint, len(records))):
            for i in range(start, stop, 256):
                stories = [r["story"].strip() for r in records[i:min(i + 256, stop)]]
                ids = encoder.encode(stories, out_type=int, add_bos=True, add_eos=False,
                                     num_threads=min(8, os.cpu_count() or 1))
                np.concatenate([np.asarray(doc, dtype="<u2") for doc in ids]).astype("<u2", copy=False).tofile(out)
            if start == 0:
                midpoint_bytes = out.tell()
    return len(records), midpoint_bytes


def write_splits(archive, encoder, staging):
    shards = {}
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            name = Path(member.name).name
            if not member.isfile() or not name.endswith(".json") or name.startswith("."):
                continue
            if name in shards:
                raise ValueError(f"Duplicate shard name {name}")
            temp = staging / f"shard-{len(shards)}.bin"
            with tar.extractfile(member) as stream:
                records = json.load(stream)
            count, midpoint_bytes = encode_shard(records, encoder, temp)
            shards[name] = (temp, count, midpoint_bytes)
            print(f"Tokenized {name}: {count:,} stories", flush=True)
    if len(shards) < 2:
        raise ValueError("Expected separate training and validation shards")
    held_out, *training = sorted(shards)
    path, count, midpoint = shards[held_out]
    with path.open("rb") as source, (staging / "val.bin").open("wb") as val, (staging / "test.bin").open("wb") as test:
        val.write(source.read(midpoint))
        shutil.copyfileobj(source, test)
    path.unlink()
    with (staging / "train.bin").open("wb") as train:
        for name in training:
            path = shards[name][0]
            with path.open("rb") as source:
                shutil.copyfileobj(source, train)
            path.unlink()
    counts = {"train": sum(shards[name][1] for name in training),
              "val": count // 2, "test": count - count // 2}
    splits = {}
    for split, stories in counts.items():
        path = staging / f"{split}.bin"
        splits[split] = {"tokens": path.stat().st_size // 2, "stories": stories, "sha256": digest(path)}
    return {**PROTOCOL, "held_out_shard": held_out, "train_shards": training, "splits": splits}


def prepare(root):
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / "manifest.json"
    with (root / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if manifest.is_file():
            saved = json.loads(manifest.read_text())
            if any(saved.get(k) != v for k, v in PROTOCOL.items()):
                raise ValueError("Existing data uses a different protocol; choose a fresh data directory")
            for split in ("train", "val", "test"):
                path = root / f"{split}.bin"
                entry = saved["splits"][split]
                if path.stat().st_size != 2 * entry["tokens"] or digest(path) != entry["sha256"]:
                    raise ValueError(f"Existing {split} data differs from its manifest")
            print(f"Verified {manifest}", flush=True)
            return
        archive, tokenizer = root / ARCHIVE, root / "tokenizer.model"
        download(archive, DATA_URL, ARCHIVE_SHA)
        download(tokenizer, TOKENIZER_URL, TOKENIZER_SHA)
        encoder = spm.SentencePieceProcessor(model_file=str(tokenizer))
        if encoder.vocab_size() != 32000 or encoder.bos_id() != 1:
            raise ValueError("Unexpected TinyStories tokenizer vocabulary or BOS")
        with tempfile.TemporaryDirectory(dir=root, prefix=".build-") as tmp:
            staging = Path(tmp)
            metadata = write_splits(archive, encoder, staging)
            (staging / manifest.name).write_text(json.dumps(metadata, indent=2) + "\n")
            for name in ("train.bin", "val.bin", "test.bin", manifest.name):
                os.replace(staging / name, root / name)
        print(f"Prepared {manifest}: {metadata['splits']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", "--output-dir", required=True, type=Path)
    prepare(parser.parse_args().data_dir)
