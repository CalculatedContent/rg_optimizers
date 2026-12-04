"""Remeasure validation, test and all 18 spectra along a frozen 20k Shakespeare SGDM replay."""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import sys
import zipfile
from pathlib import Path

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["SHORT_GPT_DEVICE"] = "cpu"

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "2026-11-24_five_seeds"
ORIGINAL = ROOT.parent / "2026-11-24_sgdm_replay"
PARENT_COMMIT = "23ba932c01d63653985c28ef9df5ef3804ee4297"
CHECKPOINT_BLOBS = {
    1340: "9951cf00516ff0490c8355a2736cc463d1a08129",
    1341: "1fc488d79f99977213ee8dbe43753fe3f5bad06c",
    1342: "10853a6d46406d554a12df46d31fc557f6cf836e",
    1343: "49debd3a91a556fd43ed5113ab6bda1e49c7c5c4",
    1344: "75898711e6cf39c8b47396d5e9bb3f682acd4121",
}

sys.path.insert(0, str(SOURCE))
import run_additional_seed as frozen
import numpy as np

run = frozen.run
torch = run.torch


def same_tree(left, right):
    if isinstance(left, torch.Tensor):
        return torch.is_tensor(right) and torch.equal(left, right)
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(same_tree(left[k], right[k]) for k in left)
    if isinstance(left, (list, tuple)):
        return type(left) is type(right) and len(left) == len(right) and all(
            same_tree(a, b) for a, b in zip(left, right)
        )
    if isinstance(left, np.ndarray):
        return np.array_equal(left, right)
    return left == right


def write_csv(path, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def fits(seed, step, spectrum):
    if spectrum["successful_fits"] != 18 or len(spectrum["matrices"]) != 18:
        raise ValueError(f"Incomplete spectra for seed {seed} step {step}")
    rows = []
    for matrix in spectrum["matrices"]:
        fit, = matrix["fits"]
        k, m, n = fit["num_pl_spikes"], fit["M"], fit["N"]
        if fit["status"] != "success" or not (0 < k <= m <= n and m == min(matrix["shape"])):
            raise ValueError(f"Invalid fit for {seed}/{step}/{matrix['matrix']}")
        rows.append(dict(seed=seed, step=step, matrix=matrix["matrix"], alpha=fit["alpha"], D=fit["D"],
                         k=k, M=m, N=n, k_over_M=k/m))
    return rows


def evaluate(model, rng, data, seed, step, reference):
    rng_before = run.base.rng_state(rng)
    weights = run.weights_digest(model)
    val = run.base.full_eval(model, data["validation"])
    test = run.base.full_eval(model, data["test"])
    layers = fits(seed, step, run.base.spectrum(model.state_dict()))
    if not same_tree(rng_before, run.base.rng_state(rng)) or run.weights_digest(model) != weights:
        raise RuntimeError("Measurement changed the training state")
    for name, metric in [("validation", val), ("test", test)]:
        if metric["evaluated_targets"] != len(data[name]) - 1 or not math.isfinite(metric["perplexity"]):
            raise ValueError(f"Invalid {name} evaluation")
    recorded = reference["validation"]
    if val["evaluated_targets"] != recorded["evaluated_targets"]:
        raise ValueError("The replay used different validation targets")
    dy = val["loss_nats_per_character"] - recorded["loss_nats_per_character"]
    dc = round(val["evaluated_targets"] * (val["next_character_accuracy"] - recorded["next_character_accuracy"]))
    alpha = sum(x["alpha"]*x["k_over_M"] for x in layers) / sum(x["k_over_M"] for x in layers)
    return dict(seed=seed, step=step, test_ppl=test["perplexity"], test_loss=test["loss_nats_per_character"],
                test_accuracy=test["next_character_accuracy"], test_targets=test["evaluated_targets"],
                validation_ppl=val["perplexity"], validation_loss=val["loss_nats_per_character"],
                validation_accuracy=val["next_character_accuracy"], validation_targets=val["evaluated_targets"],
                validation_ce_delta=dy, validation_correct_delta=dc, alpha_k_over_M=alpha,
                weights_sha256=weights, matched_saved_weights=None), layers


def train(seed, output):
    packages = frozen.verify()
    run.runtime.DEVICE = "cpu"
    run.runtime.initialize()
    original = ORIGINAL / "runs" / f"seed_{seed}"
    reference = json.loads((original / "sgdm" / f"seed_{seed}" / "result.json").read_text())
    steps = list(range(0, 20001, 500))
    if not reference["completed"] or [row["step"] for row in reference["history"]] != steps:
        raise ValueError("Incomplete archived run")
    raw = (original / "checkpoints.zip").read_bytes()
    blob = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
    if blob != CHECKPOINT_BLOBS[seed]:
        raise ValueError("Original checkpoint archive hash mismatch")
    output.mkdir(parents=True, exist_ok=True)
    data = run.base.load_data(SOURCE / "data/input.txt")
    model, opt, rng, recipe = run.setup("sgdm", seed)
    rows, matrices, anchors, test_anchors = [], [], {}, {}
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        for step, ref in zip(steps, reference["history"]):
            for update in range(max(0, step-500), step):
                run.previous.update(model, opt, rng, data["train"], update, recipe, run.SCHEDULE)
            row, layers = evaluate(model, rng, data, seed, step, ref)
            if step in (2000, 20000):
                saved = torch.load(io.BytesIO(archive.read(f"checkpoint_{step}.pt")), map_location="cpu", weights_only=False)
                if saved["identity"] != reference["identity"] or saved["progress"]["step"] != step:
                    raise ValueError("Original checkpoint identity mismatch")
                anchors[str(step)] = dict(
                    model_bitwise_equal=same_tree(model.state_dict(), saved["model"]),
                    optimizer_bitwise_equal=same_tree(opt.state_dict(), saved["optimizer"]),
                    minibatch_rng_equal=torch.equal(rng.get_state(), saved["rng"]["train_rng"]),
                )
                if not anchors[str(step)]["minibatch_rng_equal"]:
                    raise RuntimeError(f"Minibatch sequence changed at {step}")
                row["matched_saved_weights"] = anchors[str(step)]["model_bitwise_equal"]
            for key in ("endpoint", "validation_selected"):
                snapshot = reference[key]
                if snapshot["step"] == step:
                    metric = snapshot["metrics"]["test"]
                    if metric["evaluated_targets"] != row["test_targets"]:
                        raise ValueError("Test target count mismatch")
                    test_anchors[key] = dict(step=step, ce_delta=row["test_loss"]-metric["loss_nats_per_character"],
                            correct_delta=round(row["test_targets"]*(row["test_accuracy"]-metric["next_character_accuracy"])))
            rows.append(row)
            matrices.extend(layers)
            print(f"SGDM {seed} at {step}: test PPL {row['test_ppl']:.6f}, validation CE delta {row['validation_ce_delta']:+.3g}", flush=True)
    matched = sum(abs(row["validation_ce_delta"]) <= 1e-7 and row["validation_correct_delta"] == 0 for row in rows)
    exact = (matched == len(steps) and all(all(a.values()) for a in anchors.values())
             and all(abs(t["ce_delta"]) <= 1e-7 and t["correct_delta"] == 0 for t in test_anchors.values()))
    for row in rows:
        row["exact_archive_replay"] = exact
    audit = dict(seed=seed, exact_archive_replay=exact, anchors=anchors, test_anchors=test_anchors,
                 matched_validation_checkpoints=matched, total_validation_checkpoints=len(steps),
                 max_abs_validation_ce_delta=max(abs(row["validation_ce_delta"]) for row in rows),
                 source_checkpoint_commit=PARENT_COMMIT, checkpoint_archive_git_blob=blob,
                 reference_identity=reference["identity"], schedule=run.SCHEDULE, recipe=recipe,
                 runtime=run.runtime.environment(), packages=packages,
                 weights_and_measurements="Uninterrupted replay from the original initialization; each row's perplexity and 18 matrix fits measure the same weights.",
                 github_run_id=os.getenv("GITHUB_RUN_ID"), github_sha=os.getenv("GITHUB_SHA"))
    write_csv(output / "metrics.csv", rows)
    write_csv(output / "matrices.csv", matrices)
    run.base.write_json(output / "audit.json", audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True, choices=CHECKPOINT_BLOBS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    train(args.seed, args.output)
