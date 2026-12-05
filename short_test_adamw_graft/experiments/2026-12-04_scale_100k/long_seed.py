"""Run one uninterrupted Tiny Shakespeare seed across time-limited Actions jobs."""
import argparse
import json
import math
import os
from pathlib import Path
import signal
import tempfile
import time
from datetime import datetime, timezone

import extend

parent = extend.parent
run = parent.run


def utc():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(path.read_text())


def write_history(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as writer:
        for row in rows:
            writer.write(json.dumps(row, separators=(",", ":")) + "\n")
    tmp.replace(path)


def bootstrap(folder, source, arm, seed):
    if source is None:
        # Use the original validator, including its checkpoint ZIP member hash.
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            source = Path(temp)
            extend.seed_from_parent(source, arm, seed)
            return bootstrap(folder, source, arm, seed)

    prov = read(source / "provenance.json")
    if ((prov["arm"], prov["seed"]) != (arm, seed) or prov["schedule"] != extend.SCHEDULE
            or prov["continuation_source_sha256"] != run.base.sha(Path(extend.__file__))):
        raise ValueError("Source arm, seed or continuation design differs")
    previous = source / "last.pt"
    old_identity = dict(arm=arm, seed=seed, design_sha256=run.base.sha(source / "provenance.json"))
    snapshot = run.torch.load(previous, map_location="cpu", weights_only=False)
    data = snapshot["progress"]
    start = data["step"]
    if (snapshot["identity"] != old_identity or not extend.START <= start <= extend.END
            or start % run.SCHEDULE["checkpoint_every"]):
        raise ValueError("Invalid source checkpoint identity or update count")
    digest = run.base.sha(previous)
    receipt = source / "execution.json"
    if receipt.exists():
        execution = read(receipt)
        if execution["step"] == start and execution["checkpoint_sha256"] != digest:
            raise ValueError("Source checkpoint differs from its execution record")

    grid = run.SCHEDULE["eval_every"]
    history = data.pop("history")
    extend.verify_history(history, start - start % grid)
    write_history(folder / f"metrics-origin-{start}.jsonl", history)
    lineage = dict(schema=1, arm=arm, seed=seed, imported_at_step=start,
                   source_checkpoint_sha256=digest, source_provenance=prov,
                   runner_sha256=run.base.sha(Path(__file__)))
    run.base.write_json(folder / "provenance.json", lineage)
    snapshot["identity"] = dict(arm=arm, seed=seed, design_sha256=run.base.sha(folder / "provenance.json"))
    tmp = folder / "bootstrap.tmp"
    run.torch.save(snapshot, tmp)
    tmp.replace(folder / "last.pt")


def measure(model, data, step, radii):
    row = parent.EXAMINE(model, data, step)
    row["train"] = run.base.full_eval(model, data["train"])
    row["test"] = run.base.full_eval(model, data["test"])
    norms = {name: run.torch.linalg.vector_norm(param.detach()).item()
             for name, param in model.named_parameters() if name in radii}
    row["projection_frobenius_norms"] = norms
    row["max_relative_norm_error"] = max(abs(norms[name] / radius - 1) for name, radius in radii.items())
    if not row["max_relative_norm_error"] < 1e-5:
        raise FloatingPointError(f"Hyperball norm drift at update {step}")
    # Every split, all 18 fitted matrices, and all 16 fixed radii must survive.
    if len(row["alpha"]["matrices"]) != 18 or len(norms) != 16 or any(
        row[split]["evaluated_targets"] <= 0 for split in ("train", "validation", "test")
    ):
        raise ValueError(f"Incomplete measurement at update {step}")
    return row


def save_spectra(folder, model, radii, step):
    if step % 20_000:
        return
    path = folder / f"spectra-{step}.json"
    if path.exists():
        return
    spectra = {}
    with run.torch.no_grad():
        for name, param in model.named_parameters():
            if name not in radii:
                continue
            # CPU FP64 SVD neither mutates the model nor consumes the training RNG.
            weight = param.detach().to(device="cpu", dtype=run.torch.float64)
            values = run.torch.linalg.svdvals(weight).square()
            trace = values.sum().item()
            if not math.isfinite(trace) or trace <= 0:
                raise FloatingPointError(f"Invalid projection energy in {name} at {step}")
            normalized = (values / trace).tolist()
            # Singular-value routines omit the exact null space of a wide matrix.
            normalized.extend([0.0] * (weight.shape[1] - len(normalized)))
            spectra[name] = dict(shape=list(weight.shape), trace=trace,
                                 eigenvalues_descending=normalized)
    if set(spectra) != set(radii) or len(spectra) != 16:
        raise ValueError(f"Incomplete spectral snapshot at {step}")
    run.base.write_json(path, dict(step=step, normalization="eigenvalues of W.T W / trace(W.T W)",
                                   matrices=spectra))


def train(args):
    deadline = time.monotonic() + 60 * args.minutes
    stopping = False

    def request_stop(signum, frame):
        nonlocal stopping
        stopping = True

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, request_stop)

    folder = args.state
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint = folder / "last.pt"
    parent.frozen.verify()
    run.runtime.DEVICE = "cpu"
    run.runtime.initialize()
    with run.previous.lock(folder / "long.lock"):
        if not checkpoint.exists():
            if (folder / "progress.json").exists():
                raise FileNotFoundError("Expected the last checkpoint for this trajectory")
            bootstrap(folder, args.source_state, args.arm, args.seed)
        prov = read(folder / "provenance.json")
        if ((prov["arm"], prov["seed"]) != (args.arm, args.seed)
                or prov["runner_sha256"] != run.base.sha(Path(__file__))):
            raise ValueError("Single-seed runner or identity changed")
        parent_prov = prov["source_provenance"]
        for name, expected in parent_prov["parent_sources"].items():
            if run.base.sha(extend.PARENT / name) != expected:
                raise ValueError(f"Original implementation changed: {name}")
        identity = dict(arm=args.arm, seed=args.seed, design_sha256=run.base.sha(folder / "provenance.json"))
        model, opt, rng, recipe = parent.setup(args.arm, args.seed)
        data = run.base.load_data(parent.SOURCE / "data/input.txt")
        p = run.restore_checkpoint(checkpoint, model, opt, rng, identity)
        start = p["step"]
        receipt = folder / "progress.json"
        if receipt.exists():
            stored = read(receipt)
            if (stored["step"] == start and stored.get("checkpoint_sha256")
                    and stored["checkpoint_sha256"] != run.base.sha(checkpoint)):
                raise ValueError("Resume checkpoint differs from its final segment digest")
        radii = parent_prov["initial_projection_norms"]
        save_spectra(folder, model, radii, start)
        # The frozen schedule's decay ended at 17k; the original update routine
        # continues at the same floor indefinitely. No scheduler or RNG restarts.
        schedule = extend.SCHEDULE
        began = time.monotonic()
        started_utc = utc()
        print(f"{args.arm} seed {args.seed} resuming update {start} at {started_utc}", flush=True)
        measure_every = schedule["eval_every"]
        save_every = schedule["checkpoint_every"]
        journal = folder / f"metrics-after-{start}.jsonl"

        # Each new metric goes to a single segment; rolling checkpoints carry
        # the optimizer, RNG, best model, and counters, without copying old fits.
        with journal.open("w", buffering=1) as writer:
            while True:
                before = time.monotonic()
                loss, norm = run.previous.update(model, opt, rng, data["train"], p["step"], recipe, schedule)
                run.runtime.synchronize()
                p["training_seconds"] += time.monotonic() - before
                p["step"] += 1
                step = p["step"]
                if step % measure_every == 0:
                    row = measure(model, data, step, radii)
                    save_spectra(folder, model, radii, step)
                    val = row["validation_loss"]
                    if not math.isfinite(val):
                        raise FloatingPointError(f"Nonfinite validation loss at update {step}")
                    row.update(lr=opt.param_groups[0]["lr"], last_minibatch_loss=loss,
                               gradient_norm_before_clip=norm)
                    writer.write(json.dumps(row, separators=(",", ":")) + "\n")
                    if p["best_loss"] is None or val < p["best_loss"]:
                        p.update(best_loss=val, best_step=step, best_state=run.runtime.cpu_tree(model.state_dict()))
                    print(f"{utc()} {args.arm} seed {args.seed} step {step} val {val:.6f} "
                          f"wall_updates_per_hour={(step - start) * 3600 / (time.monotonic() - began):.1f}", flush=True)
                if step % save_every == 0:
                    writer.flush()
                    run.save_checkpoint(checkpoint, model, opt, rng, p, identity)
                    elapsed = time.monotonic() - began
                    record = dict(**identity, step=step, best_step=p["best_step"],
                                  best_validation_loss=p["best_loss"], segment_started_utc=started_utc,
                                  segment_start_step=start, segment_elapsed_seconds=elapsed,
                                  updates_per_hour=(step - start) * 3600 / elapsed,
                                  total_training_seconds=p["training_seconds"], checkpoint_utc=utc(),
                                  github_run_id=os.getenv("GITHUB_RUN_ID"),
                                  github_run_attempt=os.getenv("GITHUB_RUN_ATTEMPT"))
                    run.base.write_json(folder / "progress.json", record)
                    if stopping or time.monotonic() >= deadline:
                        record["checkpoint_sha256"] = run.base.sha(checkpoint)
                        run.base.write_json(folder / "progress.json", record)
                        print(f"Saved {args.arm} seed {args.seed} at update {step}", flush=True)
                        return


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("kronh", "muonh"))
    parser.add_argument("seed", type=int, choices=run.SEEDS)
    parser.add_argument("--minutes", type=float, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--source-state", type=Path)
    args = parser.parse_args()
    if not math.isfinite(args.minutes) or args.minutes <= 0:
        parser.error("--minutes must be finite and positive")
    train(args)
