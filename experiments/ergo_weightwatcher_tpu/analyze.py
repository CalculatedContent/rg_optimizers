"""Analyze the BF16 ERGO shards sequentially on one TPU. Outputs live on the data disk."""

import argparse
import fcntl
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import time

import pandas as pd

REPO = "Amazon-FMR/Ergo-bf16"
REVISION = "173c7520f36aca27fd694aeb5835c42b1a182827"
SHARDS = [f"model-{n:05d}-of-00065.safetensors" for n in range(1, 66)]
PILOT_EXCLUSION = "layers.0.attention.wo"
ID_COLUMNS = ["layer_id", "name", "source_layer_id", "shard"]


def hub_request(args, **kwargs):
    # Keep the optional HF credential out of process arguments and logs.
    token = os.environ.get("HF_TOKEN")
    if token:
        if "\r" in token or "\n" in token:
            raise ValueError("HF_TOKEN contains a line break")
        return subprocess.run(["curl", "-H", "@-", *args], input=f"Authorization: Bearer {token}\n".encode(),
                              **kwargs)
    return subprocess.run(["curl", *args], **kwargs)


def atomic_frame(frame, target):
    tmp = target.with_name(target.name + ".tmp")
    if target.suffix == ".csv":
        frame.to_csv(tmp, index=False)
    else:
        frame.to_pickle(tmp)
    tmp.replace(target)


def inventory():
    url = f"https://huggingface.co/api/models/{REPO}/revision/{REVISION}?blobs=true"
    data = json.loads(hub_request(["-fsSL", "--retry", "5", url], stdout=subprocess.PIPE, check=True).stdout)
    files = {x["rfilename"]: x for x in data["siblings"] if x["rfilename"].endswith(".safetensors")}
    if data["sha"] != REVISION or sorted(files) != SHARDS:
        raise ValueError("Unexpected model revision or shard inventory")
    return [files[name] for name in SHARDS]


def valid_shard(path, entry):
    if not path.is_file() or path.stat().st_size != entry["size"]:
        return False
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest() == entry["lfs"]["sha256"]


def stage_shard(data, target, entry):
    target.parent.mkdir(parents=True, exist_ok=True)
    if valid_shard(target, entry):
        return
    if target.exists() or target.is_symlink():
        print(f"Replacing invalid staging file {target}", flush=True)
        target.unlink()  # Only remove the runner's staging entry, even for a broken symlink.
    for existing in (data / target.name, Path.home() / "ergo-describe" / "shard-00003" / target.name):
        if valid_shard(existing, entry):
            target.symlink_to(existing)
            return

    part = target.with_suffix(".part")
    for attempt in range(1, 5):
        if part.exists() and part.stat().st_size >= entry["size"]:
            if valid_shard(part, entry):
                part.replace(target)
                return
            part.unlink()
        remaining = entry["size"] - (part.stat().st_size if part.exists() else 0)
        if shutil.disk_usage(target.parent).free < remaining + 512 * 1024**2:
            raise OSError(f"Insufficient space for {target.name} on {target.parent}")
        url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{target.name}?download=true&t={time.time_ns()}"
        print(f"Downloading {target.name}, attempt {attempt}", flush=True)
        result = hub_request(["-fLsS", "--connect-timeout", "30", "--speed-time", "180",
                                 "--speed-limit", "1024", "-C", "-", "-o", str(part), url])
        if result.returncode == 0 and valid_shard(part, entry):
            part.replace(target)
            return
        if result.returncode in (33, 36):
            part.unlink(missing_ok=True)
        if attempt < 4:
            time.sleep(5 * attempt)
    raise RuntimeError(f"Could not verify {target.name}. Rerun to resume.")


def analyze_shard(watcher, filename, partial, benchmark=None):
    description = watcher.describe(include_moe_experts=True)
    if description.empty:
        raise RuntimeError(f"WeightWatcher described no layers in {filename}")
    layers = description[["layer_id", "name"]].drop_duplicates()
    if filename == SHARDS[1]:
        layers = layers[layers.name != PILOT_EXCLUSION]
    if benchmark == "ten":
        selected = []
        for expert in range(5):
            for projection in ("down_proj", "up_proj"):
                suffix = f".{projection}.expert_{expert:03d}"
                match = layers[layers.name.str.endswith(suffix)]
                if len(match) != 1:
                    raise ValueError(f"Expected one {suffix} projection in {filename}, found {len(match)}")
                selected.append(match)
        layers = pd.concat(selected)
    elif benchmark == "shard":
        # Measure both routed projection shapes before the longer shard run.
        priority = layers.name.str.endswith((".up_proj.expert_000", ".down_proj.expert_000"))
        layers = pd.concat([layers[priority], layers[~priority]])
    print(f"{filename}: {len(layers)} matrices to analyze", flush=True)
    if layers.empty or layers.layer_id.duplicated().any() or layers.name.duplicated().any():
        raise ValueError(f"Missing or ambiguous layers in {filename}")

    rows = pd.read_pickle(partial) if partial.exists() else pd.DataFrame()
    expected = list(layers.itertuples(index=False, name=None))
    if not rows.empty:
        saved = list(rows[["source_layer_id", "name"]].itertuples(index=False, name=None))
        if saved != expected[:len(saved)] or not rows.shard.eq(filename).all():
            raise ValueError(f"Checkpoint does not match {filename}: {partial}")

    for local_id, name in expected[len(rows):]:
        print(f"Starting {filename} / {name}", flush=True)
        start = time.monotonic()
        row = watcher.analyze(layers=[int(local_id)], randomize=True, ERG=True, svd_method="fast",
                              include_moe_experts=True)
        if (row is None or len(row) != 1 or row.name.iat[0] != name
                or row.layer_id.iat[0] != local_id):
            raise RuntimeError(f"Unexpected analysis result for {filename} / {name}")
        row = row.assign(source_layer_id=int(local_id), shard=filename,
                         analysis_seconds=round(time.monotonic() - start, 2))
        rows = pd.concat([rows, row], ignore_index=True)
        atomic_frame(rows, partial)
        if benchmark == "ten":
            atomic_frame(rows, partial.parent / "details.00003.csv")
        print(f"Saved layer {local_id} in {row.analysis_seconds.iat[0]} s ({len(rows)}/{len(layers)})", flush=True)
        if benchmark == "shard" and priority.sum() == len(rows) == 2:
            routed = layers.name.str.contains(".expert_", regex=False).sum()
            hours = rows.analysis_seconds.mean() * routed / 3600
            print(f"First two expert projections suggest {hours:.1f} h for this shard's "
                  f"{routed} routed matrices (early estimate)", flush=True)


def process_shards(data, output, entries, make_watcher, keep_shards=False, staging=None):
    frames = []
    for number, entry in enumerate(entries, 1):
        filename = entry["rfilename"]
        final = output / f"details.{number:05d}.df"
        partial = output / f"details.{number:05d}.partial.df"
        model = (staging or output / "staging") / f"{number:05d}" / filename
        if not final.exists():
            if number == 1:
                # This pinned shard contains only the two vocabulary matrices and a 1-D norm.
                print(f"Skipping {filename}: embeddings/output head", flush=True)
                atomic_frame(pd.DataFrame(columns=ID_COLUMNS), final)
            else:
                stage_shard(data, model, entry)
                watcher = make_watcher(model.parent)
                analyze_shard(watcher, filename, partial)
                partial.replace(final)
                del watcher
                print(f"Finished {filename}: {final}", flush=True)

        frame = pd.read_pickle(final)
        if number == 1:
            if not frame.empty:
                raise ValueError(f"Unexpected rows in the embedding checkpoint {final}")
        else:
            if (frame.empty or not frame.shard.eq(filename).all()
                    or not frame.source_layer_id.is_unique or not frame.layer_id.equals(frame.source_layer_id)):
                raise ValueError(f"Invalid shard checkpoint: {final}")
            if number == 2 and not (output / "first-details.csv").exists():
                atomic_frame(frame, output / "first-details.csv")
            frames.append(frame)
        if not keep_shards:
            model.unlink(missing_ok=True)  # An existing input in the data root is only symlinked.
            model.with_suffix(".part").unlink(missing_ok=True)

    # Per-shard files retain WW's IDs. Only the final model-wide dataframe is renumbered.
    next_id = None
    for frame in frames:
        if next_id is not None:
            frame["layer_id"] = range(next_id, next_id + len(frame))
        next_id = int(frame.layer_id.max()) + 1
    merged = pd.concat(frames, ignore_index=True)
    if not merged.layer_id.is_unique:
        raise ValueError("Duplicate model-wide layer IDs")
    atomic_frame(merged, output / "details.df")
    atomic_frame(merged, output / "details.csv")
    print(f"COMPLETE: {len(merged)} layers in {output / 'details.df'}", flush=True)


def benchmark_moe_shard(data, output, make_watcher, benchmark="shard", staging=None):
    """Time selected shard 3 matrices and resume their own checkpoint."""
    output.mkdir(parents=True, exist_ok=True)
    final = output / "details.00003.df"
    partial = output / "details.00003.partial.df"
    start = time.monotonic()
    if not final.exists():
        filename = SHARDS[2]
        model = (staging or output / "staging") / filename
        stage_shard(data, model, inventory()[2])
        print(f"Shard ready after {time.monotonic() - start:.1f} s", flush=True)
        analyze_shard(make_watcher(model.parent), filename, partial, benchmark=benchmark)
        partial.replace(final)
    frame = pd.read_pickle(final)
    atomic_frame(frame, output / "details.00003.csv")
    print(f"COMPLETE: {len(frame)} matrices, {frame.analysis_seconds.sum() / 3600:.2f} h summed "
          f"analysis, {(time.monotonic() - start) / 3600:.2f} h wall time this invocation", flush=True)
    if benchmark == "ten":
        print(f"Mean analyze() time: {frame.analysis_seconds.mean():.2f} s per matrix", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keep-shards", action="store_true", help="Retain downloaded weights on disk.")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--benchmark-moe-shard", dest="benchmark", action="store_const", const="shard",
                       help="Time shard 3 with all experts and save a separate checkpoint.")
    modes.add_argument("--benchmark-10", dest="benchmark", action="store_const", const="ten",
                       help="Time the up and down projections of experts 000–004 on shard 3.")
    args = parser.parse_args()
    mount = Path(os.environ.get("DATA_MOUNT", "/mnt/disks/rg-data"))
    if not os.path.ismount(mount):
        raise SystemExit(f"Data disk is not mounted at {mount}; run setup.sh first.")
    data = mount / "ergo-results"
    output = data / "ww-ergo-pr403"
    output.mkdir(parents=True, exist_ok=True)

    with (output / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"Another worker is using {output}")

        import weightwatcher as ww
        from weightwatcher import RMT_Util as rmt

        if getattr(rmt._tpu_device, "type", None) != "tpu":
            raise SystemExit("WeightWatcher did not select a TPU; run setup.sh first.")
        logging.basicConfig(level=logging.WARNING)
        print(f"Using {rmt._tpu_device} for {REPO}@{REVISION}", flush=True)
        def make_watcher(path):
            return ww.WeightWatcher(model=str(path), log_level=logging.INFO)

        if args.benchmark == "shard":
            # Keep the original single-shard benchmark resumable, including its staged download.
            benchmark_moe_shard(data, output / "moe-shard-00003", make_watcher)
        else:
            staging = Path(os.environ.get("ERGO_STAGING_DIR", Path.home() / ".cache" / "ww-ergo")) / REVISION
            if args.benchmark == "ten":
                benchmark_moe_shard(data, output / "benchmark-10-reuse-esd", make_watcher, "ten", staging / "00003")
            else:
                full = output / "full-moe"
                full.mkdir(exist_ok=True)
                process_shards(data, full, inventory(), make_watcher, args.keep_shards, staging)


if __name__ == "__main__":
    main()
