"""Five long standard-Muon Tiny Shakespeare pilots, frozen benchmark and resumable diagnostics."""
import argparse
import contextlib
import importlib.util
import io
import json
import math
import sys
import time
from pathlib import Path
from unittest.mock import patch

import torch
import weightwatcher as ww

ROOT = Path(__file__).resolve().parent
GRID = ROOT.parent / "2026-12-07_muon_grid" / "experiment.py"
spec = importlib.util.spec_from_file_location("short_muon_reference", GRID)
grid = importlib.util.module_from_spec(spec)
spec.loader.exec_module(grid)
run = grid.run
SEED = grid.SEED
ORIGINAL_UPDATE = run.previous.update
ORIGINAL_EXAMINE = run.examine
ORIGINAL_ANALYZE = ww.WeightWatcher.analyze
ORIGINAL_SCHEDULE = dict(run.SCHEDULE)
TARGET = 400000

# Match the original 100-step warmup. Hold peak Muon LR for sustained arms.
# Non-Muon AdamW groups follow the same original schedule in every arm.
CONFIGS = {
    "control": (0.005, 0.95, "original"),
    "hold005": (0.005, 0.95, "constant"),
    "hold010": (0.010, 0.95, "constant"),
    "hold020": (0.020, 0.95, "constant"),
    "momentum99": (0.005, 0.99, "constant"),
}


class BudgetReached(Exception):
    pass


def clipped_analysis(self, *args, **kwargs):
    kwargs["fix_fingers"] = "clip_xmax"
    return ORIGINAL_ANALYZE(self, *args, **kwargs)


def weighted_summary(spectrum):
    rows = []
    for matrix in spectrum["matrices"]:
        if len(matrix["fits"]) != 1:
            continue
        f = matrix["fits"][0]
        a, k, m, d = (f.get("alpha"), f.get("num_pl_spikes"), f.get("M"), f.get("D"))
        if f.get("status") != "success":
            continue
        if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in (a, k, m, d)):
            continue
        if k <= 0 or m <= 0 or d < 0:
            continue
        rows.append((matrix["matrix"], a, k/m, (k/m)/(d+0.02)))
    def avg(subset, col):
        total = sum(x[col] for x in subset)
        return sum(x[1]*x[col] for x in subset)/total if total else None
    blocks = [r for r in rows if ".h." in r[0]]
    return dict(n=len(rows), blocks_n=len(blocks),
                alpha_k_over_M=avg(rows, 2), alpha_confidence=avg(rows, 3),
                blocks_alpha_k_over_M=avg(blocks, 2), blocks_alpha_confidence=avg(blocks, 3))


def split_qkv(state):
    """Supplemental Q/K/V fits only; never count them in the packed-matrix average."""
    rows = []
    saved = run.base.rng_state(torch.Generator())
    try:
        for name, w in state.items():
            if not name.endswith(".attn.c_attn.weight"):
                continue
            assert w.ndim == 2 and w.shape[0] == 3*w.shape[1], (name, w.shape)
            for tag, part in zip(("Q", "K", "V"), w.detach().cpu().chunk(3, dim=0)):
                m = torch.nn.Sequential(torch.nn.Linear(part.shape[1], part.shape[0], bias=False))
                with torch.no_grad():
                    m[0].weight.copy_(part)
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    raw = ORIGINAL_ANALYZE(ww.WeightWatcher(m))
                    fixed = ORIGINAL_ANALYZE(ww.WeightWatcher(m), fix_fingers="clip_xmax")
                rows.append(dict(matrix=name, projection=tag, shape=list(part.shape),
                                 raw=json.loads(raw.to_json(orient="records")),
                                 clip_xmax=json.loads(fixed.to_json(orient="records"))))
    finally:
        torch.set_rng_state(saved["torch_rng"])
        run.base.restore_rng(saved, torch.Generator())
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, choices=CONFIGS)
    p.add_argument("--until", type=int, required=True, choices=(20000, 100000, TARGET))
    p.add_argument("--deadline", type=float, required=True)
    a = p.parse_args()
    lr, momentum, mode = CONFIGS[a.config]
    grid.MUON_LR, grid.MUON_MOMENTUM = lr, momentum
    out = ROOT / "runs" / a.config
    out.mkdir(parents=True, exist_ok=True)
    weights = out / "weights"
    weights.mkdir(exist_ok=True)
    folder = out / "muon" / f"seed_{SEED}"
    last = folder / "last.pt"
    run.runtime.DEVICE = "cpu"
    run.runtime.initialize()
    grid.frozen.verify()
    data = run.base.load_data(grid.SOURCE / "data/input.txt")
    schedule = dict(ORIGINAL_SCHEDULE, max_steps=TARGET)
    if mode == "constant":
        schedule.update(floor_fraction=1.0, cosine_end=101)
    manifest = out / "design.json"
    design = dict(config=a.config, seed=SEED, target_steps=TARGET,
                  muon_lr=lr, momentum=momentum, schedule=schedule,
                  adamw_schedule=ORIGINAL_SCHEDULE, adamw=run.ADAM,
                  analysis="Raw and fix_fingers=clip_xmax WeightWatcher 0.7.7; packed 18 matrices; separate QKV diagnostic excluded from averages; no weight modification.",
                  eval_every_early=500, eval_every_late=2000, switch_step=20000,
                  selection="Validation perplexity only; test and alpha not used to choose recipes.",
                  benchmark=run.design(), initial_weights_sha256=run.weights_digest(grid.setup("muon", SEED)[0]),
                  driver_sha256=run.base.sha(Path(__file__)))
    if manifest.exists():
        saved = json.loads(manifest.read_text())
        # Environment metadata may differ on later runners; scientific design must not.
        for key in ("config","seed","target_steps","muon_lr","momentum","schedule","adamw_schedule","adamw","driver_sha256","initial_weights_sha256"):
            assert saved[key] == design[key], key
    else:
        run.base.write_json(manifest, design)
    design_hash = run.base.sha(manifest)
    adam_lr = run.ADAM["peak_lr"]

    def muon_step(opt):
        for group in opt.adam.param_groups:
            group["lr"] = adam_lr
        opt.muon.step()
        opt.adam.step()

    def update(model, opt, rng, ids, step, recipe, current_schedule):
        nonlocal adam_lr
        if step % current_schedule["checkpoint_every"] == 0 and time.time() >= a.deadline:
            raise BudgetReached()
        adam_lr = run.previous.lr_at(step, run.ADAM, ORIGINAL_SCHEDULE)
        return ORIGINAL_UPDATE(model, opt, rng, ids, step, recipe, current_schedule)

    def examine(model, data, step):
        row = ORIGINAL_EXAMINE(model, data, step)
        with patch.object(ww.WeightWatcher, "analyze", clipped_analysis):
            fixed = run.base.spectrum(model.state_dict())
        row["alpha_clip_xmax"] = fixed
        row["weighted_raw"] = weighted_summary(row["alpha"])
        row["weighted_clip_xmax"] = weighted_summary(fixed)
        row["qkv_separate"] = split_qkv(model.state_dict())
        row["adamw_lr"] = run.previous.lr_at(max(0, step-1), run.ADAM, ORIGINAL_SCHEDULE)
        # Full validation is evaluated at every observation; sample train loss already included.
        # Full train/test at the final endpoint and selected validation checkpoint.
        if step % 10000 == 0:
            row["train"] = run.base.full_eval(model, data["train"])
        if step == 0 or step % 5000 == 0:
            path = weights / f"step_{step:06d}.pt"
            tmp = path.with_suffix(".tmp")
            torch.save(run.runtime.cpu_tree(model.state_dict()), tmp)
            tmp.replace(path)
        # Durable per-observation JSON independent of the endpoint result.
        observations = out / "observations"
        observations.mkdir(exist_ok=True)
        run.base.write_json(observations / f"step_{step:06d}.json", row)
        print(json.dumps(dict(step=step, validation_ppl=row["validation"]["perplexity"],
              alpha_raw=row["weighted_raw"], alpha_clip_xmax=row["weighted_clip_xmax"])), flush=True)
        return row

    try:
        with patch.object(run, "setup", grid.setup), patch.object(run, "ARMS", ("muon",)), \
             patch.object(grid.MuonAdam, "step", muon_step), patch.object(run.previous, "update", update):
            if not last.exists() and time.time() < a.deadline:
                run.preflight(data)
            with patch.object(run, "examine", examine):
                for end, interval in ((min(a.until, 20000), 500), (a.until, 2000)):
                    if interval == 2000 and a.until <= 20000:
                        continue
                    progress = json.loads((folder/"progress.json").read_text())["step"] if (folder/"progress.json").exists() else 0
                    if progress < end:
                        run.trial(out, data, "muon", SEED, dict(schedule, eval_every=interval), end, design_hash)
    except BudgetReached:
        print("Runner time budget reached; preserving resumable partial trajectory.", flush=True)
    finally:
        if last.exists():
            ckpt = torch.load(last, map_location="cpu", weights_only=False)
            progress = ckpt["progress"]
            run.base.write_json(out/"history.json", progress["history"])
            run.base.write_json(out/"status.json", dict(config=a.config, step=progress["step"],
                target=TARGET, best_step=progress["best_step"], best_loss=progress["best_loss"],
                completed=(progress["step"] == TARGET and (folder/"result.json").exists())))
            print((out/"status.json").read_text(), flush=True)


if __name__ == "__main__":
    main()
