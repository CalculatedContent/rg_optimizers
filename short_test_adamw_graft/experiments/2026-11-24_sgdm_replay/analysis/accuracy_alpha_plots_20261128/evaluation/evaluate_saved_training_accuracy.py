#!/usr/bin/env python3
"""Evaluate existing Shakespeare SGDM checkpoints. This script never trains.

Example (Python 3.12, torch==2.14.1+cpu, numpy==2.3.5):
  python evaluate_saved_training_accuracy.py --cache-dir ./checkpoint_cache --output-dir ./evaluation

The five 2,000-update checkpoints receive full training/validation evaluation.
Seed 1340 at 20,000 updates is re-evaluated as an execution consistency check.
The five archived 20,000-update training metrics remain the reported endpoints.
"""
import argparse
import concurrent.futures
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import statistics
import sys
import time
import urllib.request
import zipfile

REPOSITORY = "CalculatedContent/rg_optimizers"
COMMIT = "23ba932c01d63653985c28ef9df5ef3804ee4297"
EXPERIMENT = "short_test_adamw_graft/experiments/2026-11-24_sgdm_replay"
FROZEN = "short_test_adamw_graft/experiments/2026-11-24_five_seeds/frozen_source"
DATA_PATH = "short_test_adamw_graft/experiments/2026-11-24_five_seeds/experiment_inputs.zip"
RUN_ID = "45386899611"
DESIGN = "20a53764a5736ec0b291f4f1473e331d4ab7f6941f5387d87723997cd3e00509"
ARCHIVES = {
    1340: ("9951cf00516ff0490c8355a2736cc463d1a08129", 18350168),
    1341: ("1fc488d79f99977213ee8dbe43753fe3f5bad06c", 18350548),
    1342: ("10853a6d46406d554a12df46d31fc557f6cf836e", 18348330),
    1343: ("49debd3a91a556fd43ed5113ab6bda1e49c7c5c4", 18349481),
    1344: ("75898711e6cf39c8b47396d5e9bb3f682acd4121", 18351704),
}
SOURCES = {
    "common.py": (FROZEN + "/short_test/common.py", "4bfa41f7a098a202744b7982b8586473d5fcfd4b80077095c490a4a7c3809954"),
    "vendor/model.py": (FROZEN + "/short_test/vendor/model.py", "7c01703240dbec5d554527dc666e35b3df8391d0b117fddc07afcf325a21d11c"),
    "input.txt": (DATA_PATH, "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"),
}


def raw_url(path):
    return f"https://raw.githubusercontent.com/{REPOSITORY}/{COMMIT}/{path}"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download(path, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        temporary = destination.with_suffix(destination.suffix + ".part")
        with urllib.request.urlopen(raw_url(path), timeout=120) as response, temporary.open("wb") as f:
            while block := response.read(1024 * 1024):
                f.write(block)
        temporary.replace(destination)
    return destination


def acquire_seed(cache, seed):
    directory = cache / f"seed_{seed}"
    archive_path = f"{EXPERIMENT}/runs/seed_{seed}/checkpoints.zip"
    archive = download(archive_path, directory / "checkpoints.zip")
    expected_blob, expected_size = ARCHIVES[seed]
    data = archive.read_bytes()
    assert len(data) == expected_size, (seed, "archive size")
    blob = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
    assert blob == expected_blob, (seed, "archive Git blob hash")
    members = []
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert set(z.namelist()) == {"checkpoint_2000.pt", "checkpoint_20000.pt"}
        for step in (2000, 20000):
            name = f"checkpoint_{step}.pt"
            destination = directory / name
            checkpoint_data = z.read(name)
            if not destination.exists():
                destination.write_bytes(checkpoint_data)
            assert destination.read_bytes() == checkpoint_data
            members.append(dict(step=step, bytes=len(checkpoint_data), sha256=sha256(destination)))
    record_path = f"{EXPERIMENT}/runs/seed_{seed}/sgdm/seed_{seed}/result.json"
    record = download(record_path, directory / "result.json")
    execution = download(f"{EXPERIMENT}/runs/seed_{seed}/execution.json", directory / "execution.json")
    e = json.loads(execution.read_text())
    assert str(e["github"]["GITHUB_RUN_ID"]) == RUN_ID
    r = json.loads(record.read_text())
    assert r["completed"] and r["seed"] == seed and r["design_sha256"] == DESIGN
    assert r["endpoint"]["step"] == 20000
    return dict(seed=seed, repository_path=archive_path, archive_git_blob_sha=blob,
                archive_sha256=sha256(archive), archive_bytes=len(data), members=members,
                result_sha256=sha256(record), result_source_url=raw_url(record_path),
                execution_sha256=sha256(execution))


def alpha(record):
    matrices = record["alpha"]["matrices"]
    assert len(matrices) == 18
    names = [m["matrix"] for m in matrices]
    assert len(set(names)) == 18 and names.count("transformer.wte.weight") == 1
    assert "lm_head.weight" not in names
    fits = [m["fits"][0] for m in matrices]
    assert all(f["status"] == "success" for f in fits)
    weights = [math.sqrt(f["num_pl_spikes"]) / (f["D"] + 0.02) for f in fits]
    return sum(w * f["alpha"] for w, f in zip(weights, fits)) / sum(weights)


def state_digest(state):
    """SHA256 of sorted state keys, dtype, shape and contiguous CPU tensor bytes."""
    digest = hashlib.sha256()
    for key in sorted(state):
        value = state[key].detach().cpu().contiguous()
        header = json.dumps([key, str(value.dtype), list(value.shape)], separators=(",", ":")).encode()
        digest.update(len(header).to_bytes(8, "big")); digest.update(header)
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def stats(values):
    mean = statistics.mean(values)
    sd = statistics.stdev(values)
    half = 2.7764451051977987 * sd / math.sqrt(len(values))
    return dict(n=len(values), mean=mean, sample_sd=sd, ci95_halfwidth=half,
                ci95_lower=mean-half, ci95_upper=mean+half)


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=Path("checkpoint_cache"))
    parser.add_argument("--output-dir", type=Path, default=Path("evaluation"))
    args = parser.parse_args()
    args.cache_dir = args.cache_dir.resolve(); args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[variable] = "1"
    source = args.cache_dir / "frozen_evaluator"
    source_receipts = []
    for local_name, (repository_path, expected_hash) in SOURCES.items():
        if local_name == "input.txt":
            input_archive = download(repository_path, args.cache_dir / "experiment_inputs.zip")
            archive_data = input_archive.read_bytes()
            input_blob = hashlib.sha1(b"blob " + str(len(archive_data)).encode() + b"\0" + archive_data).hexdigest()
            assert input_blob == "25b01339f5a2e9827a9a7f30217209db681733a5"
            with zipfile.ZipFile(input_archive) as z:
                input_bytes = z.read("data/input.txt")
            assert hashlib.sha256(input_bytes).hexdigest() == expected_hash
            local_path = source / local_name
            local_path.parent.mkdir(parents=True, exist_ok=True)
            local_path.write_bytes(input_bytes)
        else:
            local_path = download(repository_path, source / local_name)
        assert sha256(local_path) == expected_hash, local_name
        source_receipts.append(dict(path=repository_path, member="data/input.txt" if local_name == "input.txt" else None,
                                    sha256=expected_hash, url=raw_url(repository_path)))
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        archives = list(pool.map(lambda seed: acquire_seed(args.cache_dir, seed), ARCHIVES))
    print("Verified all five checkpoint archives and frozen evaluator/data", flush=True)
    sys.path.insert(0, str(source))
    import torch
    import numpy as np
    import common
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    assert torch.__version__ == "2.14.1+cpu", "Use the archived CPU Torch release"
    data = common.load_data(source / "input.txt")
    assert len(data["train"]) == 1003854
    rows = []; consistency = []
    started = time.time()
    for seed in ARCHIVES:
        directory = args.cache_dir / f"seed_{seed}"
        record = json.loads((directory / "result.json").read_text())
        for step in (2000, 20000):
            h = next(h for h in record["history"] if h["step"] == step)
            checkpoint = torch.load(directory / f"checkpoint_{step}.pt", map_location="cpu", weights_only=False)
            assert checkpoint["identity"] == record["identity"]
            assert checkpoint["progress"]["step"] == step
            checkpoint_history = checkpoint["progress"]["history"]
            assert checkpoint_history[-1] == h
            assert all(v.dtype == torch.float32 for v in checkpoint["model"].values())
            weight_hash = state_digest(checkpoint["model"])
            row = dict(seed=seed, step=step, equivalent_epochs=step*768/(len(data["train"])-1),
                       confidence_tail_alpha=alpha(h), checkpoint_state_sha256=weight_hash,
                       checkpoint_file_sha256=sha256(directory / f"checkpoint_{step}.pt"))
            if step == 2000 or (step == 20000 and seed == 1340):
                model = common.GPT(common.GPTConfig(**common.ARCHITECTURE))
                model.load_state_dict(checkpoint["model"], strict=True)
                assert model.transformer.wte.weight.data_ptr() == model.lm_head.weight.data_ptr()
                train_metrics = common.full_eval(model, data["train"])
                validation_metrics = common.full_eval(model, data["validation"])
                assert state_digest(model.state_dict()) == weight_hash
                expected_val = h["validation"]
                check = dict(seed=seed, step=step,
                             validation_ce_difference=validation_metrics["loss_nats_per_character"]-expected_val["loss_nats_per_character"],
                             validation_accuracy_difference=validation_metrics["next_character_accuracy"]-expected_val["next_character_accuracy"],
                             evaluated_validation_targets=validation_metrics["evaluated_targets"],
                             validation_expected=expected_val, validation_evaluated=validation_metrics)
                if step == 20000:
                    expected_train = record["endpoint"]["metrics"]["train"]
                    check.update(train_expected=expected_train, train_evaluated=train_metrics,
                                 train_ce_difference=train_metrics["loss_nats_per_character"]-expected_train["loss_nats_per_character"],
                                 train_accuracy_difference=train_metrics["next_character_accuracy"]-expected_train["next_character_accuracy"])
                consistency.append(check)
                print(json.dumps(dict(seed=seed, step=step, training_accuracy=train_metrics["next_character_accuracy"],
                                      validation_ce_difference=check["validation_ce_difference"],
                                      elapsed_seconds=time.time()-started)), flush=True)
            if step == 2000:
                row.update(train=train_metrics, training_metric_source="New full-training-split evaluation of archived 2000-update checkpoint")
            else:
                row.update(train=record["endpoint"]["metrics"]["train"], training_metric_source="Original archived full-training-split evaluation at 20000 updates")
            rows.append(row)
            write_json(args.output_dir / "training_accuracy_seed_values.json", rows)
            write_json(args.output_dir / "runtime_consistency_checks.json", consistency)
    summaries = []
    for step in (2000, 20000):
        selected = [r for r in rows if r["step"] == step]
        summaries.append(dict(step=step, equivalent_epochs=step*768/(len(data["train"])-1),
                              alpha=stats([r["confidence_tail_alpha"] for r in selected]),
                              training_accuracy=stats([r["train"]["next_character_accuracy"] for r in selected]),
                              training_ce=stats([r["train"]["loss_nats_per_character"] for r in selected]),
                              training_perplexity=stats([r["train"]["perplexity"] for r in selected])))
    cpu_lines = []
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        cpu_lines = sorted(set(line for line in cpuinfo.read_text().splitlines() if line.startswith(("model name", "vendor_id"))))
    audit = dict(repository=REPOSITORY, commit=COMMIT, source_run_id=RUN_ID, design_sha256=DESIGN,
                 evaluation_only=True, training_updates_performed=0,
                 original_source_files_modified=False, frozen_sources=source_receipts, archives=archives,
                 runtime=dict(python=sys.version, torch=torch.__version__, numpy=np.__version__,
                              platform=platform.platform(), cpu=cpu_lines,
                              torch_threads=torch.get_num_threads(), torch_interop_threads=torch.get_num_interop_threads(),
                              precision="CPU float32", torch_build=torch.__config__.show()),
                 evaluator="Unchanged frozen common.full_eval, non-overlapping context64 blocks with complete final tail",
                 train_characters=len(data["train"]), train_targets=len(data["train"])-1,
                 validation_targets=len(data["validation"])-1, targets_per_update=768,
                 equivalent_epochs="updates * 12 * 64 / 1003853; random windows with replacement, not literal passes",
                 alpha="Ordinary fitted alpha weighted by sqrt(num_pl_spikes)/(D+0.02), all18unique matrices, tied token/output once; original matching-step fits",
                 state_hash="SHA256 over sorted state keys: 8-byte big-endian header length, compact JSON [key,dtype,shape], contiguous CPU tensor bytes",
                 accuracy_coverage="Full train accuracy at2k and20k only; no intervening training accuracy trajectory exists in the archive",
                 uncertainty="Equal seed weights; sample SD;95% Student-t confidence interval withdf4",
                 elapsed_evaluation_seconds=time.time()-started,
                 consistency_checks=consistency,
                 validation_max_abs_ce_difference=max(abs(c["validation_ce_difference"]) for c in consistency),
                 validation_max_abs_accuracy_difference=max(abs(c["validation_accuracy_difference"]) for c in consistency))
    write_json(args.output_dir / "training_accuracy_summary.json", summaries)
    write_json(args.output_dir / "evaluation_audit.json", audit)
    print(json.dumps(summaries, indent=2), flush=True)


if __name__ == "__main__":
    main()
