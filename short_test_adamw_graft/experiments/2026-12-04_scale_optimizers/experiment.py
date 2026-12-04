"""Train one seed with the frozen Tiny Shakespeare protocol."""
import argparse
import json
import os
import shutil
import sys
import zipfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "2026-11-24_five_seeds"
ADAMH = ROOT.parent / "2026-12-04_adamh"
sys.path.insert(0, str(SOURCE))
import run_additional_seed as frozen
from graft import _BLOCK_WEIGHT
from optimizers import make_optimizer

run = frozen.run
ARMS = json.loads((ROOT / "arms.json").read_text())
EXAMINE = run.examine


def setup(arm, seed):
    model, _, rng = run.previous.setup(seed, run.ADAM)
    projections = {n: p for n, p in model.named_parameters() if _BLOCK_WEIGHT.fullmatch(n)}
    if len(projections) != 16:
        raise ValueError("Expected the 16 attention and MLP projection weights")
    others = [p for n, p in model.named_parameters() if n not in projections]
    opt, metadata = make_optimizer(arm, projections, others, seed=seed)
    metadata = dict(metadata, peak_lr=run.ADAM["peak_lr"])
    return model, opt, rng, metadata


def train(arm, seed):
    frozen.verify()
    run.runtime.DEVICE = "cpu"
    run.runtime.initialize()
    data = run.base.load_data(SOURCE / "data/input.txt")
    job = ROOT / "runs" / arm / f"seed_{seed}"
    job.mkdir(parents=True, exist_ok=True)
    model, _, _, recipe = setup(arm, seed)
    radii = {n: run.torch.linalg.vector_norm(p.detach()).item()
             for n, p in model.named_parameters() if _BLOCK_WEIGHT.fullmatch(n)}
    initial = run.weights_digest(model)
    baseline = json.loads((ADAMH / "runs" / f"seed_{seed}" / "execution.json").read_text())
    if initial != baseline["initial_weights_sha256"]:
        raise ValueError("Initial weights differ from the matched, archived AdamH seed")
    del model

    design = run.design()
    design.update(arms=[arm], recipes={arm: recipe}, projection_names=sorted(radii),
                  additional_sources={p: run.base.sha(ROOT / p) for p in
                                      ("experiment.py", "optimizers.py", "muon.py", "kron.py", "arms.json")},
                  evaluation="Full train, validation and test at initialization and every 500 steps; "
                             "spectra of 18 unique matrices. Plain k/M weighted arithmetic mean.")
    design_path = job / "design.json"
    if design_path.exists() and json.loads(design_path.read_text()) != json.loads(json.dumps(design)):
        raise ValueError("Saved seed belongs to a different experiment design")
    run.base.write_json(design_path, design)
    design_hash = run.base.sha(design_path)
    result_path = job / "result.json"
    archive_path = job / "checkpoints.zip"

    def examine(model, data, step):
        row = EXAMINE(model, data, step)
        row["train"] = run.base.full_eval(model, data["train"])
        row["test"] = run.base.full_eval(model, data["test"])
        norms = {n: run.torch.linalg.vector_norm(p.detach()).item()
                 for n, p in model.named_parameters() if n in radii}
        row["projection_frobenius_norms"] = norms
        row["max_relative_norm_error"] = max(abs(value/radii[n]-1) for n, value in norms.items())
        if not row["max_relative_norm_error"] < 1e-5:
            raise FloatingPointError(f"Hyperball norm drift at step {step}")
        return row

    hash_path = job / "checkpoint_hashes.json"
    if not (result_path.exists() and archive_path.exists() and hash_path.exists()):
        with patch.object(run, "setup", setup), patch.object(run, "examine", examine):
            snapshot = job / "last.pt"
            fixed = job / "checkpoint_2000.pt"
            if not fixed.exists():
                run.trial(ROOT / "runs", data, arm, seed, run.SCHEDULE, 2000, design_hash)
                if json.loads((job / "progress.json").read_text())["step"] != 2000:
                    raise ValueError("The staged checkpoint is not at 2000 updates")
                shutil.copyfile(snapshot, fixed)
            run.trial(ROOT / "runs", data, arm, seed, run.SCHEDULE, 20000, design_hash)
            if json.loads((job / "progress.json").read_text())["step"] != 20000:
                raise ValueError("Endpoint checkpoint is incomplete")
            members = {"checkpoint_2000.pt": fixed, "checkpoint_20000.pt": snapshot}
            hashes = {name: run.base.sha(path) for name, path in members.items()}
            tmp = archive_path.with_suffix(".tmp")
            with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as bundle:
                for name, path in members.items():
                    bundle.write(path, name)
            with zipfile.ZipFile(tmp) as bundle:
                if bundle.testzip() is not None:
                    raise OSError("Checkpoint ZIP failed CRC verification")
            tmp.replace(archive_path)
            run.base.write_json(hash_path, hashes)
            fixed.unlink()
            snapshot.unlink()
    result = json.loads(result_path.read_text())
    if result["identity"] != {"arm":arm,"seed":seed,"design_sha256":design_hash} or not result["completed"]:
        raise ValueError("Completed result belongs to a different identity")
    if [r["step"] for r in result["history"]] != list(range(0, 20001, 500)):
        raise ValueError("Measurements are incomplete")
    run.base.write_json(job / "execution.json", dict(seed=seed, arm=arm, initial_weights_sha256=initial,
                        initial_projection_norms=radii, runtime=run.runtime.environment(),
                        github={k:os.getenv(k) for k in ("GITHUB_RUN_ID","GITHUB_SHA","RUNNER_OS","ImageVersion")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm",choices=ARMS)
    parser.add_argument("seed",type=int,choices=run.SEEDS)
    args = parser.parse_args()
    train(args.arm,args.seed)
