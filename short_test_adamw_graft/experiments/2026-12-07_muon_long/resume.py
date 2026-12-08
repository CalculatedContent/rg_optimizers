"""Resume a trusted original long Muon checkpoint; no fresh-start fallback."""
import argparse
import importlib.util
import json
import math
import time
from pathlib import Path
from unittest.mock import patch
import torch
import weightwatcher as ww

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("original_long", ROOT/"experiment.py")
long = importlib.util.module_from_spec(spec)
spec.loader.exec_module(long)
run, grid = long.run, long.grid
SEED = long.SEED

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, choices=long.CONFIGS)
    p.add_argument("--deadline", required=True, type=float)
    p.add_argument("--ceiling", type=int, default=2000000)
    a = p.parse_args()
    out = ROOT/"runs"/a.config
    folder = out/"muon"/f"seed_{SEED}"
    last = folder/"last.pt"
    manifest = out/"design.json"
    assert last.is_file() and manifest.is_file(), "Refusing to start from zero"
    assert not (folder/"numerical_failure.json").exists(), "Prior numerical failure; inspect manually"
    design = json.loads(manifest.read_text())
    lr, momentum, mode = long.CONFIGS[a.config]
    assert design["config"] == a.config and design["seed"] == SEED
    assert (design["muon_lr"], design["momentum"]) == (lr, momentum)
    assert design["driver_sha256"] == run.base.sha(ROOT/"experiment.py")
    assert design["adamw_schedule"] == long.ORIGINAL_SCHEDULE
    assert ww.__version__ == "0.7.7"
    design_hash = run.base.sha(manifest)
    identity = dict(arm="muon",seed=SEED,design_sha256=design_hash)
    snapshot = torch.load(last,map_location="cpu",weights_only=False)
    assert snapshot["identity"] == identity
    progress = snapshot["progress"]
    start = progress["step"]
    assert 100000 <= start < a.ceiling and start % 250 == 0
    assert progress["history"][-1]["step"] <= start
    assert all("weighted_clip_xmax" in r and "qkv_separate" in r for r in progress["history"])
    assert "muon" in snapshot["optimizer"] and "adam" in snapshot["optimizer"]
    assert snapshot["optimizer"]["muon"]["state"] and snapshot["optimizer"]["adam"]["state"]
    initial_training_seconds = progress["training_seconds"]
    del snapshot, progress
    grid.MUON_LR, grid.MUON_MOMENTUM = lr, momentum
    run.runtime.DEVICE = "cpu"
    run.runtime.initialize()
    grid.frozen.verify()
    data = run.base.load_data(grid.SOURCE/"data/input.txt")
    assert run.weights_digest(grid.setup("muon",SEED)[0]) == design["initial_weights_sha256"]
    schedule = dict(design["schedule"],max_steps=a.ceiling,eval_every=2000)
    # lr_at depends on warmup, cosine_end and floor_fraction, not max_steps.
    # Keep the original design hash to restore the exact optimizer/RNG state.
    assert all(run.previous.lr_at(s,{"peak_lr":lr},schedule) ==
               run.previous.lr_at(s,{"peak_lr":lr},design["schedule"])
               for s in (0,99,100,17000,start,start+1,a.ceiling-1))
    old_result = folder/"result.json"
    if old_result.exists():
        original = json.loads(old_result.read_text())
        assert original["identity"] == identity and original["endpoint"]["step"] == start
        old_result.rename(folder/f"segment1_result_{start}.json")
    # A lock/progress file may have been absent from an artifact; rebuild only from verified snapshot.
    run.base.write_json(folder/"progress.json",dict(**identity,step=start))
    weights = out/"weights"
    weights.mkdir(exist_ok=True)
    observations = out/"observations"
    observations.mkdir(exist_ok=True)
    run.base.write_json(out/"continuation_design.json",dict(source_run=47968834029,
        source_design_sha256=design_hash,source_step=start,ceiling=a.ceiling,
        schedule=schedule,adamw_schedule=design["adamw_schedule"],
        source_training_seconds=initial_training_seconds,
        spectral_method="WeightWatcher 0.7.7 raw + clip_xmax; separate Q/K/V excluded from packed mean"))
    adam_lr = run.ADAM["peak_lr"]

    def muon_step(opt):
        for group in opt.adam.param_groups:
            group["lr"] = adam_lr
        opt.muon.step()
        opt.adam.step()

    def update(model,opt,rng,ids,step,recipe,current_schedule):
        nonlocal adam_lr
        if step % current_schedule["checkpoint_every"] == 0 and time.time() >= a.deadline:
            raise long.BudgetReached()
        adam_lr = run.previous.lr_at(step,run.ADAM,long.ORIGINAL_SCHEDULE)
        return long.ORIGINAL_UPDATE(model,opt,rng,ids,step,recipe,current_schedule)

    def examine(model,data,step):
        row = long.ORIGINAL_EXAMINE(model,data,step)
        with patch.object(ww.WeightWatcher,"analyze",long.clipped_analysis):
            fixed = run.base.spectrum(model.state_dict())
        assert fixed["successful_fits"] == 18
        assert all("num_fingers" in m["fits"][0] and "raw_alpha" in m["fits"][0] for m in fixed["matrices"])
        row["alpha_clip_xmax"] = fixed
        row["weighted_raw"] = long.weighted_summary(row["alpha"])
        row["weighted_clip_xmax"] = long.weighted_summary(fixed)
        row["qkv_separate"] = long.split_qkv(model.state_dict())
        row["adamw_lr"] = run.previous.lr_at(max(0,step-1),run.ADAM,long.ORIGINAL_SCHEDULE)
        if step % 10000 == 0:
            row["train"] = run.base.full_eval(model,data["train"])
            row["test"] = run.base.full_eval(model,data["test"])
        if step % 5000 == 0:
            path = weights/f"step_{step:06d}.pt"
            tmp = path.with_suffix(".tmp")
            torch.save(run.runtime.cpu_tree(model.state_dict()),tmp)
            tmp.replace(path)
        run.base.write_json(observations/f"step_{step:06d}.json",row)
        print(json.dumps(dict(step=step,validation_ppl=row["validation"]["perplexity"],
            alpha_raw=row["weighted_raw"],alpha_clip_xmax=row["weighted_clip_xmax"])),flush=True)
        return row

    print(f"Resuming {a.config} from verified step {start}; extended ceiling {a.ceiling}",flush=True)
    try:
        with patch.object(run,"setup",grid.setup),patch.object(run,"ARMS",("muon",)), \
             patch.object(grid.MuonAdam,"step",muon_step),patch.object(run.previous,"update",update), \
             patch.object(run,"examine",examine):
            run.trial(out,data,"muon",SEED,schedule,a.ceiling,design_hash)
    except long.BudgetReached:
        print("Soft deadline reached; retaining full restart state.",flush=True)
    finally:
        checkpoint = torch.load(last,map_location="cpu",weights_only=False)
        assert checkpoint["identity"] == identity
        progress = checkpoint["progress"]
        assert progress["step"] >= start
        run.base.write_json(out/"history.json",progress["history"])
        status = dict(config=a.config,source_step=start,step=progress["step"],target=a.ceiling,
            best_step=progress["best_step"],best_loss=progress["best_loss"],
            best_validation_ppl=math.exp(progress["best_loss"]),
            cumulative_training_seconds=progress["training_seconds"],
            continuation_training_seconds=progress["training_seconds"]-initial_training_seconds,
            last_observation_step=progress["history"][-1]["step"],
            last_observation_validation_ppl=progress["history"][-1]["validation"]["perplexity"],
            last_observation_alpha_clip_xmax=progress["history"][-1]["weighted_clip_xmax"],
            completed=progress["step"]==a.ceiling)
        run.base.write_json(out/"status.json",status)
        print(json.dumps(status),flush=True)

if __name__ == "__main__":
    main()
