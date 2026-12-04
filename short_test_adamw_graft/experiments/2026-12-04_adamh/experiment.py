"""Run the frozen five-seed character GPT protocol with Adam with Hyperball."""
import argparse
import json
import os
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path
from unittest.mock import patch

from adamh import AdamH

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "2026-11-24_five_seeds"
sys.path.insert(0, str(SOURCE))
import run_additional_seed as frozen
from graft import _BLOCK_WEIGHT

run = frozen.run
PEAK_PROJECTION_LR = 0.00630
PEAK_ADAM_LR = run.ADAM["peak_lr"]
ORIGINAL_EXAMINE = run.examine
REFERENCE = "https://marin.community/blog/2026/05/11/delphi/"


def setup(arm, seed):
    if arm != "adamh":
        raise ValueError(f"Unknown arm {arm!r}")
    model, _, rng = run.previous.setup(seed, run.ADAM)
    projections = {name: p for name, p in model.named_parameters() if _BLOCK_WEIGHT.fullmatch(name)}
    if len(projections) != 16:
        raise ValueError(f"Expected 16 block projection matrices, found {list(projections)}")
    others = [p for name, p in model.named_parameters() if name not in projections]
    groups = [dict(params=list(projections.values()), hyperball=True), dict(params=others, hyperball=False)]
    opt = AdamH(groups, lr=PEAK_ADAM_LR, relative_lr_ratio=PEAK_PROJECTION_LR / PEAK_ADAM_LR,
                betas=tuple(run.ADAM["betas"]), eps=1e-8)
    return model, opt, rng, dict(optimizer="AdamH", peak_lr=PEAK_ADAM_LR)


def train(seed):
    frozen.verify()
    run.runtime.DEVICE = "cpu"
    run.runtime.initialize()
    data = run.base.load_data(SOURCE / "data/input.txt")
    out = ROOT / "runs" / f"seed_{seed}"
    out.mkdir(parents=True, exist_ok=True)
    model, opt, _, _ = setup("adamh", seed)
    initial_norms = {name: opt.state[p]["initial_norm"].item() for name, p in model.named_parameters()
                     if _BLOCK_WEIGHT.fullmatch(name)}
    initialization_hash = run.weights_digest(model)
    del model, opt
    design = run.design()
    design.update(arms=["adamh"], recipes={"adamh": dict(optimizer="Adam with Hyperball",
                  reference=REFERENCE, projection_peak_relative_lr=PEAK_PROJECTION_LR,
                  adam_peak_lr=PEAK_ADAM_LR, projected_matrices=sorted(initial_norms),
                  betas=run.ADAM["betas"], eps=1e-8, weight_decay=0,
                  learning_rate_selection="Fixed before running any confirmation seed; no Shakespeare tuning.")},
                  additional_sources={p.name: run.base.sha(p) for p in (Path(__file__), ROOT / "adamh.py")},
                  evaluation="Full train/validation/test every 500 updates. Only validation chooses a checkpoint.")
    run.base.write_json(out / "design.json", design)
    design_hash = run.base.sha(out / "design.json")

    def examine(model, data, step):
        row = ORIGINAL_EXAMINE(model, data, step)
        row["train"] = run.base.full_eval(model, data["train"])
        row["test"] = run.base.full_eval(model, data["test"])
        norms = {name: run.torch.linalg.vector_norm(p.detach()).item() for name, p in model.named_parameters()
                 if name in initial_norms}
        row["projection_frobenius_norms"] = norms
        row["max_relative_norm_error"] = max(abs(norms[k] / radius - 1) for k, radius in initial_norms.items())
        if not row["max_relative_norm_error"] < 1e-5:
            raise RuntimeError(f"Projection norm drift at step {step}: {row['max_relative_norm_error']}")
        return row

    # Use the exact frozen trial loop, swapping only the optimizer and measurement hooks.
    hashes = {}
    with tempfile.TemporaryDirectory() as temp, patch.object(run, "setup", setup), patch.object(run, "examine", examine):
        work = Path(temp)
        job = work / "adamh" / f"seed_{seed}"
        with zipfile.ZipFile(out / "checkpoints.zip", "w", zipfile.ZIP_DEFLATED) as archive:
            for target in (2000, run.SCHEDULE["max_steps"]):
                run.trial(work, data, "adamh", seed, run.SCHEDULE, target, design_hash)
                filename = f"checkpoint_{target}.pt"
                snapshot = job / "last.pt"
                hashes[filename] = run.base.sha(snapshot)
                archive.write(snapshot, filename)
        shutil.copyfile(job / "result.json", out / "result.json")
    with zipfile.ZipFile(out / "checkpoints.zip") as archive:
        if archive.testzip() is not None:
            raise OSError("Checkpoint archive failed CRC verification")
    result = json.loads((out / "result.json").read_text())
    if not result["completed"] or [r["step"] for r in result["history"]] != list(range(0, 20001, 500)):
        raise ValueError("Seed run is incomplete")
    run.base.write_json(out / "checkpoint_hashes.json", hashes)
    run.base.write_json(out / "execution.json", dict(seed=seed, initial_weights_sha256=initialization_hash,
                        initial_projection_norms=initial_norms, runtime=run.runtime.environment(),
                        github={k: os.getenv(k) for k in ("GITHUB_RUN_ID", "GITHUB_SHA", "RUNNER_OS", "ImageVersion")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["train"])
    parser.add_argument("seed", type=int, choices=run.SEEDS)
    train(parser.parse_args().seed)
