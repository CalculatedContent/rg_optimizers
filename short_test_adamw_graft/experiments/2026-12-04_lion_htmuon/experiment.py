"""Run a matched Lion+ or HTMuon seed on the original Tiny Shakespeare protocol."""
import argparse
import csv
import gzip
import json
import math
import os
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "2026-11-24_five_seeds"
SCALE = ROOT.parent / "2026-12-04_scale_optimizers"
ADAMH = ROOT.parent / "2026-12-04_adamh"
sys.path[:0] = [str(SOURCE), str(SCALE)]
import run_additional_seed as frozen
from graft import _BLOCK_WEIGHT
from htmuon import make_htmuon
from lion_plus import LionPlus

run = frozen.run
torch = run.torch
ARMS = ("lionplus", "htmuon")
BASE_EXAMINE = run.examine
BASE_UPDATE = run.previous.update
FIELDS = ["step", "minibatch_loss", "gradient_norm_before_clip", "lr", "auxiliary_lr"]
STEPS = range(0, 20001, 500)


def setup(arm, seed):
    model, _, rng = run.previous.setup(seed, run.ADAM)
    named = dict(model.named_parameters())
    blocks = {name: weight for name, weight in named.items() if _BLOCK_WEIGHT.fullmatch(name)}
    if len(blocks) != 16:
        raise ValueError("Expected 16 attention and MLP projection weights")
    if arm == "htmuon":
        others = [p for name, p in named.items() if name not in blocks]
        optimizer, recipe = make_htmuon(blocks, others)
    else:
        # Match the runner's usual dimension-based weight-decay grouping.
        groups = [dict(params=[p for p in named.values() if p.ndim >= 2], weight_decay=.01),
                  dict(params=[p for p in named.values() if p.ndim < 2], weight_decay=0.)]
        optimizer = LionPlus(groups)
        recipe = dict(optimizer="Lion+", peak_lr=5e-5, betas=[.95, .98],
                      weight_decay=.01, vector_weight_decay=0., global_clip=4.,
                      reference="https://proceedings.mlr.press/v306/sfyraki26a.html")
    return model, optimizer, rng, recipe


def record_update(model, opt, rng, data, step, recipe, schedule):
    if recipe["optimizer"] == "Lion+":
        # The standard loop checks the raw norm. LionPlus applies its own global clip.
        schedule = dict(schedule, grad_clip=math.inf)
    return BASE_UPDATE(model, opt, rng, data, step, recipe, schedule)


def preflight(arm, seed, data):
    with tempfile.TemporaryDirectory() as tmp:
        model, opt, rng, recipe = setup(arm, seed)
        for step in range(2):
            record_update(model, opt, rng, data["train"], step, recipe, run.SCHEDULE)
        cp = Path(tmp) / "smoke.pt"
        identity = dict(arm=arm, seed=seed)
        run.save_checkpoint(cp, model, opt, rng, {"step": 2}, identity)
        expected = record_update(model, opt, rng, data["train"], 2, recipe, run.SCHEDULE)
        digest = run.weights_digest(model)
        model, opt, rng, recipe = setup(arm, seed)
        run.restore_checkpoint(cp, model, opt, rng, identity)
        replay = record_update(model, opt, rng, data["train"], 2, recipe, run.SCHEDULE)
        if expected != replay or digest != run.weights_digest(model):
            raise RuntimeError("Optimizer or batch RNG failed exact checkpoint replay")
        print(f"{arm} seed {seed} passed three updates and exact checkpoint replay", flush=True)


def save_model_and_spectrum(folder, model, step):
    weights = folder / "weights"
    parts = folder / "spectra-parts"
    weights.mkdir(exist_ok=True)
    parts.mkdir(exist_ok=True)
    # Preserve tied storage in the model file. Save synchronously before the next update.
    target = weights / f"step-{step:05}.pt"
    tmp = target.with_suffix(".tmp")
    torch.save(model.state_dict(), tmp)
    tmp.replace(target)
    matrices = {}
    with torch.no_grad():
        for name, weight in model.named_parameters():
            if weight.ndim != 2:
                continue
            eig = torch.linalg.svdvals(weight.detach().cpu().double()).square()
            if not torch.isfinite(eig).all():
                raise FloatingPointError(f"Invalid spectrum for {name} at {step}")
            matrices[name] = dict(shape=list(weight.shape), trace=eig.sum().item(),
                                  eigenvalues_descending=eig.tolist())
    if len(matrices) != 18:
        raise ValueError("Expected the spectra of 18 distinct weight matrices")
    run.base.write_json(parts / f"{step:05}.json", dict(step=step, matrices=matrices))


def update_journal(path, start):
    previous = []
    if start:
        with path.open(newline="") as stream:
            previous = [r for r in csv.DictReader(stream) if r["step"] and int(r["step"]) <= start]
        if [int(r["step"]) for r in previous] != list(range(1, start+1)):
            raise ValueError("Incomplete per-update history before the restart")
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(previous)
    tmp.replace(path)


def archive(folder, hash_fn):
    paths = [folder / "checkpoint_2000.pt", folder / "last.pt"]
    archive_path = folder / "checkpoints.zip"
    hashes_path = folder / "checkpoint_hashes.json"
    if all(p.exists() for p in paths):
        names = ("checkpoint_2000.pt", "checkpoint_20000.pt")
        hashes = {n: hash_fn(p) for n, p in zip(names, paths)}
        tmp = archive_path.with_suffix(".tmp")
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as out:
            for n, p in zip(names, paths):
                out.write(p, n)
        tmp.replace(archive_path)
        run.base.write_json(hashes_path, hashes)
    hashes = json.loads(hashes_path.read_text())
    with zipfile.ZipFile(archive_path) as src:
        import hashlib
        if set(src.namelist()) != {"checkpoint_2000.pt", "checkpoint_20000.pt"}:
            raise ValueError("Incomplete checkpoint archive")
        for name in src.namelist():
            with src.open(name) as fp:
                if hashlib.file_digest(fp, "sha256").hexdigest() != hashes[name]:
                    raise ValueError(f"Checkpoint hash mismatch for {name}")
    for path in paths:
        path.unlink(missing_ok=True)


def train(arm, seed, data):
    folder = ROOT / "runs" / arm / f"seed_{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    model, _, _, recipe = setup(arm, seed)
    initial = run.weights_digest(model)
    baseline = json.loads((ADAMH / "runs" / f"seed_{seed}" / "execution.json").read_text())
    if initial != baseline["initial_weights_sha256"]:
        raise ValueError("Initial weights differ from this seed's archived reference")
    del model
    schedule = dict(run.SCHEDULE, grad_clip=4.0 if arm == "lionplus" else 1.0)
    design = run.design()
    design.update(arms=[arm], recipes={arm: recipe}, schedule=schedule,
                  initial_weights_sha256=initial, source_files={
                      p.name: run.base.sha(p) for p in [Path(__file__), ROOT/"lion_plus.py",
                      ROOT/"htmuon.py", SCALE/"optimizers.py"]},
                  observation="All training updates, all split metrics, layer fits, raw Gram eigenvalues "
                              "and model weights every 500 updates. Full continuation checkpoints at 2k and 20k.")
    design_file = folder / "design.json"
    if design_file.exists() and json.loads(design_file.read_text()) != json.loads(json.dumps(design)):
        raise ValueError("Existing seed belongs to another training design")
    run.base.write_json(design_file, design)
    design_hash = run.base.sha(design_file)
    fixed = folder / "checkpoint_2000.pt"
    last = folder / "last.pt"
    result_file = folder / "result.json"
    if not result_file.exists():
        start = 0
        if last.exists():
            cp = torch.load(last, map_location="cpu", weights_only=False)
            start = cp["progress"]["step"]
            del cp
        if start > 2000 and not fixed.exists():
            raise ValueError("The 2k continuation checkpoint is missing")
        journal = folder / "updates.csv"
        update_journal(journal, start)

        def examine(m, d, step):
            row = BASE_EXAMINE(m, d, step)
            row["train"] = run.base.full_eval(m, d["train"])
            row["test"] = run.base.full_eval(m, d["test"])
            save_model_and_spectrum(folder, m, step)
            return row

        with journal.open("a", newline="") as stream:
            writer = csv.writer(stream)
            def traced(m, opt, rng, train_data, step, cfg, sched):
                loss, norm = record_update(m, opt, rng, train_data, step, cfg, sched)
                group = opt.param_groups[-1]
                writer.writerow((step+1, loss, norm, opt.param_groups[0]["lr"],
                                 group["lr"] * group.get("lr_scale", 1)))
                if (step+1) % sched["checkpoint_every"] == 0:
                    stream.flush()
                return loss, norm

            with patch.object(run, "setup", setup), patch.object(run, "examine", examine), \
                    patch.object(run.previous, "update", traced):
                if start <= 2000 and not fixed.exists():
                    run.trial(ROOT/"runs", data, arm, seed, schedule, 2000, design_hash)
                    shutil.copyfile(last, fixed)
                run.trial(ROOT/"runs", data, arm, seed, schedule, schedule["max_steps"], design_hash)
    result = json.loads(result_file.read_text())
    expected = dict(arm=arm, seed=seed, design_sha256=design_hash)
    if (not result["completed"] or result["identity"] != expected or
        [r["step"] for r in result["history"]] != list(STEPS)):
        raise ValueError("Incomplete or mismatched seed")
    with (folder/"updates.csv").open(newline="") as fp:
        if [int(r["step"]) for r in csv.DictReader(fp)] != list(range(1, 20001)):
            raise ValueError("Missing training updates")
    filename = folder/"spectra.jsonl.gz"
    parts = folder/"spectra-parts"
    if parts.exists():
        tmp = filename.with_suffix(".tmp")
        with gzip.open(tmp, "wt") as out:
            for step in STEPS:
                values = json.loads((parts/f"{step:05}.json").read_text())
                out.write(json.dumps(values, separators=(",", ":"))+"\n")
        tmp.replace(filename)
    with gzip.open(filename, "rt") as fp:
        if [json.loads(line)["step"] for line in fp] != list(STEPS):
            raise ValueError("Missing spectral checkpoints")
    weights = {str(step):run.base.sha(folder/"weights"/f"step-{step:05}.pt") for step in STEPS}
    archive(folder, run.base.sha)
    if parts.exists():
        shutil.rmtree(parts)
    run.base.write_json(folder/"execution.json", dict(**expected, initial_weights_sha256=initial,
                        runtime=run.runtime.environment(), github_run=os.getenv("GITHUB_RUN_ID"),
                        github_sha=os.getenv("GITHUB_SHA"), model_checkpoint_hashes=weights,
                        spectra_sha256=run.base.sha(filename), updates_sha256=run.base.sha(folder/"updates.csv")))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("arm", choices=ARMS)
    ap.add_argument("seed", type=int, choices=run.SEEDS)
    ap.add_argument("--preflight", action="store_true")
    args = ap.parse_args()
    frozen.verify()
    run.runtime.DEVICE = "cpu"
    run.runtime.initialize()
    corpus = run.base.load_data(SOURCE / "data/input.txt")
    if args.preflight:
        preflight(args.arm, args.seed, corpus)
    else:
        train(args.arm, args.seed, corpus)
