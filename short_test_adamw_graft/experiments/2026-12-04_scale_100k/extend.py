"""Continue the frozen 20k seed checkpoint to 100k, in restartable stages."""
import argparse
import json
import os
import shutil
import sys
import zipfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent / "2026-12-04_scale_optimizers"
sys.path.insert(0, str(PARENT))
import experiment as parent

run = parent.run
START = 20_000
END = 100_000
SCHEDULE = dict(run.SCHEDULE, max_steps=END)


def read(path):
    return json.loads(path.read_text())


def verify_history(history, end):
    if [row["step"] for row in history] != list(range(0, end + 1, SCHEDULE["eval_every"])):
        raise ValueError(f"Incomplete evaluation grid through step {end}")
    for row in history:
        if len(row["alpha"]["matrices"]) != 18 or len(row["projection_frobenius_norms"]) != 16:
            raise ValueError(f"Incomplete layer records at step {row['step']}")
        if not all(row[split]["evaluated_targets"] > 0 for split in ("train", "validation", "test")):
            raise ValueError(f"Incomplete split evaluation at step {row['step']}")


def seed_from_parent(folder, arm, seed):
    """Change only the identity envelope of the authenticated 20k snapshot."""
    source = PARENT / "runs" / arm / f"seed_{seed}"
    design = read(source / "design.json")
    design_hash = run.base.sha(source / "design.json")
    original_identity = dict(arm=arm, seed=seed, design_sha256=design_hash)
    original_result = read(source / "result.json")
    execution = read(source / "execution.json")
    if (original_result["identity"] != original_identity or not original_result["completed"]
            or original_result["endpoint"]["step"] != START
            or (execution["arm"], execution["seed"]) != (arm, seed)
            or design["schedule"] != run.SCHEDULE):
        raise ValueError("Initial experiment identity, endpoint or learning-rate schedule differs")
    verify_history(original_result["history"], START)
    radii = execution["initial_projection_norms"]
    if sorted(radii) != sorted(design["projection_names"]) or len(radii) != 16:
        raise ValueError("Unexpected set of initial projection radii")

    member = "checkpoint_20000.pt"
    member_hash = read(source / "checkpoint_hashes.json")[member]
    origin_file = folder / "parent-checkpoint.tmp"
    try:
        with zipfile.ZipFile(source / "checkpoints.zip") as bundle:
            with bundle.open(member) as reader, origin_file.open("wb") as writer:
                shutil.copyfileobj(reader, writer)
        if run.base.sha(origin_file) != member_hash:
            raise ValueError("Parent checkpoint SHA-256 mismatch")
        # Only load the verified checkpoint from this experiment's original job.
        snapshot = run.torch.load(origin_file, map_location="cpu", weights_only=False)
    finally:
        origin_file.unlink(missing_ok=True)
    if (snapshot["identity"] != original_identity or snapshot["progress"]["step"] != START
            or snapshot["progress"]["history"] != original_result["history"]):
        raise ValueError("Checkpoint disagrees with the archived 20k result")
    provenance = dict(arm=arm, seed=seed, parent_design_sha256=design_hash,
                      parent_checkpoint_sha256=member_hash, parent_result_sha256=run.base.sha(source / "result.json"),
                      initial_weights_sha256=execution["initial_weights_sha256"],
                      initial_projection_norms=radii, parent_sources=design["additional_sources"],
                      continuation_source_sha256=run.base.sha(Path(__file__)), schedule=SCHEDULE,
                      continued_from_step=START, parent_github=execution["github"])
    path = folder / "provenance.json"
    if path.exists() and read(path) != provenance:
        raise ValueError("An existing continuation has a different parent or protocol")
    run.base.write_json(path, provenance)
    snapshot["identity"] = dict(arm=arm, seed=seed, design_sha256=run.base.sha(path))
    tmp = folder / "bootstrap.pt.tmp"
    run.torch.save(snapshot, tmp)
    tmp.replace(folder / "last.pt")
    return provenance


def train(arm, seed, end):
    parent.frozen.verify()
    run.runtime.DEVICE = "cpu"
    run.runtime.initialize()
    out = ROOT / "runs"
    folder = out / arm / f"seed_{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    with run.previous.lock(folder / "continuation.lock"):
        last = folder / "last.pt"
        if not last.exists() and (folder / "progress.json").exists():
            raise FileNotFoundError("A staged continuation must include its saved last.pt")
        prov = read(folder / "provenance.json") if last.exists() else seed_from_parent(folder, arm, seed)
        if ((prov["arm"], prov["seed"]) != (arm, seed) or prov["schedule"] != SCHEDULE
                or prov["continuation_source_sha256"] != run.base.sha(Path(__file__))):
            raise ValueError("Continuation identity or schedule changed")
        for name, expected in prov["parent_sources"].items():
            if run.base.sha(PARENT / name) != expected:
                raise ValueError(f"Original training implementation changed: {name}")
        identity = dict(arm=arm, seed=seed, design_sha256=run.base.sha(folder / "provenance.json"))
        radii = prov["initial_projection_norms"]

        def evaluate(model, data, step):
            row = parent.EXAMINE(model, data, step)
            row["train"] = run.base.full_eval(model, data["train"])
            row["test"] = run.base.full_eval(model, data["test"])
            norms = {n: run.torch.linalg.vector_norm(p.detach()).item()
                     for n, p in model.named_parameters() if n in radii}
            row["projection_frobenius_norms"] = norms
            row["max_relative_norm_error"] = max(abs(norms[n]/r - 1) for n, r in radii.items())
            if not row["max_relative_norm_error"] < 1e-5:
                raise FloatingPointError(f"Hyperball norm drift at step {step}")
            return row

        data = run.base.load_data(parent.SOURCE / "data/input.txt")
        with patch.object(run, "setup", parent.setup), patch.object(run, "examine", evaluate):
            run.trial(out, data, arm, seed, SCHEDULE, end, identity["design_sha256"])
        snapshot = run.torch.load(last, map_location="cpu", weights_only=False)
        attained = snapshot["progress"]["step"]
        if snapshot["identity"] != identity or attained < end or attained > END:
            raise ValueError(f"Unexpected resumed endpoint {attained}")
        history = snapshot["progress"]["history"]
        verify_history(history, attained)
        run.base.write_json(folder / "history.json", history)
        if attained == END:
            result = read(folder / "result.json")
            if (result["identity"] != identity or result["endpoint"]["step"] != END
                    or not result["completed"] or result["history"] != history):
                raise ValueError("Final result disagrees with the saved continuation checkpoint")
        execution = dict(arm=arm, seed=seed, step=attained, target_steps=END,
                         initial_weights_sha256=prov["initial_weights_sha256"],
                         parent_checkpoint_sha256=prov["parent_checkpoint_sha256"],
                         checkpoint_sha256=run.base.sha(last), runtime=run.runtime.environment(),
                         github={k: os.getenv(k) for k in ("GITHUB_RUN_ID", "GITHUB_SHA", "ImageVersion")})
        run.base.write_json(folder / "execution.json", execution)
        print(f"Archived {arm} seed {seed} at {attained}, {len(history)} measured checkpoints", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=parent.ARMS)
    parser.add_argument("seed", choices=run.SEEDS, type=int)
    parser.add_argument("end", choices=(40_000, 60_000, 80_000, END), type=int)
    args = parser.parse_args()
    train(args.arm, args.seed, args.end)
