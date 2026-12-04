"""Extend verified step-100000 Shakespeare SGDM checkpoints at the frozen LR floor."""
import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
import time
import zipfile

START = 100000
CADENCE = 500
PARENT = "c9c527a272440658eda89c83e15ac9747f9bbc24"
PARENT_DIR = "short_test_adamw_graft/experiments/2026-11-28_sgdm_100k"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def check_boundary(model, data, row, run):
    measured = {}
    for name in ("validation", "test"):
        expected = row[name]
        actual = run.base.full_eval(model, data[name])
        targets = actual["evaluated_targets"]
        if targets != expected["evaluated_targets"] or targets != 55769:
            raise ValueError(f"Different {name} targets at the resume boundary")
        ce_delta = actual["loss_nats_per_character"] - expected["loss_nats_per_character"]
        correct_delta = round(targets * (actual["next_character_accuracy"] - expected["next_character_accuracy"]))
        # The input weights and data have already been hash-verified. Allow for
        # float32 reductions and tied argmax decisions on different runner CPUs.
        if not math.isfinite(ce_delta) or abs(ce_delta) > 1e-5 or abs(correct_delta) > 8:
            raise ValueError(f"Unexpected {name} discrepancy at the resume boundary: {ce_delta=}, {correct_delta=}")
        measured[name] = dict(actual=actual, archived=expected, ce_delta=ce_delta,
                              correct_delta=correct_delta)
    return measured


def export(output, rows, seed, frozen):
    summaries, layers = [], []
    for row in rows:
        summary, fits = frozen.extract_spectrum(row["alpha"])
        if summary["valid_matrix_fits"] != 18 or len(fits) != 18:
            raise ValueError(f'Missing fits at step {row["step"]}')
        weighted, mass = [], []
        for fit in fits:
            k, m = int(fit["fit_num_pl_spikes"]), int(fit["fit_M"])
            alpha = float(fit["fit_alpha"])
            if not (0 < k <= m and math.isfinite(alpha)):
                raise ValueError("Invalid tail fraction or fitted alpha")
            w = k / m
            weighted.append(w * alpha)
            mass.append(w)
            layers.append(dict(seed=seed, step=row["step"], matrix=fit["matrix"], alpha=alpha,
                               k=k, M=m, N=fit["fit_N"], D=fit["fit_D"], k_over_M=w))
        entry = dict(seed=seed, step=row["step"], alpha_k_over_M=math.fsum(weighted) / math.fsum(mass))
        for name in ("test", "validation", "training_sampled"):
            for field in ("perplexity", "next_character_accuracy", "loss_nats_per_character", "evaluated_targets"):
                entry[f"{name}_{field}"] = row[name][field]
        summaries.append(entry)
    write_csv(output / "metrics.csv", summaries)
    write_csv(output / "per_matrix.csv", layers)


def train(args):
    sys.path.insert(0, str((args.frozen_root / PARENT_DIR).resolve()))
    import continue_run as frozen
    run, torch = frozen.run, frozen.torch
    packages = frozen.launcher.verify()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    run.runtime.DEVICE = "cpu"
    run.runtime.initialize()
    data = run.base.load_data(frozen.SOURCE / "data/input.txt")
    parent = frozen.ROOT / "runs" / f"seed_{args.seed}"
    manifest = frozen.read(parent / "archive_manifest.json")
    if (manifest["seed"], manifest["step"], manifest["completed"]) != (args.seed, START, True):
        raise ValueError("Incorrect parent seed or checkpoint boundary")
    archive = manifest["checkpoint_archive"]
    archive_bytes = (parent / archive).read_bytes()
    entries = {e["path"]: e for e in manifest["files"]}
    if sha(archive_bytes) != entries[archive]["sha256"]:
        raise ValueError("Original checkpoint archive hash mismatch")
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as source:
        if source.namelist() != ["last.pt"]:
            raise ValueError("Unexpected original archive contents")
        saved_bytes = source.read("last.pt")
    if sha(saved_bytes) != manifest["checkpoint_sha256"]:
        raise ValueError("Original checkpoint member hash mismatch")
    checkpoint = torch.load(io.BytesIO(saved_bytes), map_location="cpu", weights_only=False)
    if (checkpoint["identity"]["arm"], checkpoint["identity"]["seed"], checkpoint["progress"]["step"]) != ("sgdm", args.seed, START):
        raise ValueError("Unexpected checkpoint identity")
    output = args.output
    output.mkdir(exist_ok=True, parents=True)
    checkpoint_path = output / "last.pt"
    identity = dict(arm="sgdm", seed=args.seed, parent_commit=PARENT, parent_checkpoint_sha256=manifest["checkpoint_sha256"],
                    parent_identity=checkpoint["identity"], driver_sha256=sha(Path(__file__).read_bytes()))
    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if checkpoint["identity"] != identity:
            raise ValueError("Local resume file does not match the original experiment")
    progress = checkpoint["progress"]
    initial = progress["step"]
    if not (START <= initial <= args.target and initial % CADENCE == 0):
        raise ValueError("Invalid resume step")
    expected = list(range(0, initial + 1, CADENCE))
    if [r["step"] for r in progress["history"]] != expected:
        raise ValueError("Checkpoint history is incomplete")
    audit = frozen.verify_resume(checkpoint, args.seed, data)
    model, optimizer, rng, recipe = frozen.setup_from(checkpoint, args.seed)
    schedule = dict(frozen.SCHEDULE, max_steps=args.target)
    floor = recipe["peak_lr"] * schedule["floor_fraction"]
    if any(g["lr"] != floor for g in optimizer.param_groups):
        raise ValueError("Checkpoint learning rate is off the frozen floor")
    audit["measured_boundary"] = check_boundary(model, data, progress["history"][-1], run)
    if initial == START:
        run.base.write_json(output / "boundary_100k.json", audit)
    run.base.write_json(output / "last_resume_audit.json", audit)
    def publish_state():
        run.save_checkpoint(checkpoint_path, model, optimizer, rng, progress, identity)
        run.base.write_json(output / "status.json", dict(identity=identity, packages=packages,
                            step=progress["step"], target=args.target, learning_rate=floor,
                            checkpoint_sha256=run.base.sha(checkpoint_path), completed=progress["step"] == args.target))
    for step in range(initial, args.target):
        start_time = time.monotonic()
        loss, norm = run.previous.update(model, optimizer, rng, data["train"], step, recipe, schedule)
        run.runtime.synchronize()
        progress["training_seconds"] += time.monotonic() - start_time
        progress["step"] = step + 1
        if (step + 1) % CADENCE:
            continue
        row = frozen.examine(model, rng, data, step + 1)
        row.update(lr=optimizer.param_groups[0]["lr"], last_minibatch_loss=loss, gradient_norm_before_clip=norm)
        if row["lr"] != floor:
            raise ValueError("Unexpected learning-rate change during continuation")
        progress["history"].append(row)
        if row["validation_loss"] < progress["best_loss"]:
            progress.update(best_loss=row["validation_loss"], best_step=step + 1, best_state=run.runtime.cpu_tree(model.state_dict()))
        publish_state()
        print(json.dumps(dict(seed=args.seed, step=step + 1, test_ppl=row["test"]["perplexity"])), flush=True)
    rows = [r for r in progress["history"] if r["step"] >= START]
    export(output, rows, args.seed, frozen)
    # Keep the original full fit diagnostics in last.pt and a portable JSON record.
    run.base.write_json(output / "history.json", rows)
    if progress["step"] == initial:
        publish_state()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True, choices=range(1340, 1345))
    parser.add_argument("--target", type=int, required=True)
    parser.add_argument("--frozen-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not START < args.target <= 200000 or args.target % CADENCE:
        parser.error("Supply a target from 100500 through 200000 at the evaluation cadence of 500.")
    train(args)
