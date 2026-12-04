"""Regression tests for the grid which runs on the prepared December TPU VM."""
from dataclasses import replace
import errno
import hashlib
import io
from itertools import product
import os
from pathlib import Path
import struct
import sys

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
import restart_sgdm as restart
from config import TrainingConfig
import launch
import tune


def test_seed_readonly_fineweb_cache(tmp_path, monkeypatch):
    import dataset

    work = tmp_path / "work"
    cache = work / "fineweb"
    cache.mkdir(parents=True)
    old = tmp_path / "benchmark-fineweb10B-889765ea"
    old.mkdir()
    existing, readonly, missing = dataset.VAL_NAME, "fineweb_train_000003.bin", "fineweb_train_000004.bin"
    shard = struct.pack("<256i4H", 20240520, 1, 4, *([0] * 253), 1, 2, 3, 4)
    expected = {"size": len(shard), "sha256": hashlib.sha256(shard).hexdigest()}
    manifest = {"repo": "test/fineweb", "revision": "test-pin",
                "files": {name: expected for name in (existing, readonly, missing)}}
    monkeypatch.setattr(dataset, "load_manifest", lambda: manifest)
    monkeypatch.setattr(restart, "MOUNT", tmp_path)
    (cache / existing).write_bytes(shard)
    original_inode = (cache / existing).stat().st_ino
    (old / readonly).write_bytes(shard)
    (old / readonly).chmod(0o444)
    attempts = []

    def protected_hardlink(source, destination):
        attempts.append(source)
        raise PermissionError(errno.EPERM, "Operation not permitted", os.fspath(source))

    monkeypatch.setattr(os, "link", protected_hardlink)
    config = TrainingConfig.from_json(restart.CONFIG)
    restart.seed_cache(work, config)
    restart.seed_cache(work, config)
    assert attempts == [old / readonly]
    assert (cache / existing).stat().st_ino == original_inode
    assert (cache / readonly).read_bytes() == shard
    assert not (cache / readonly).samefile(old / readonly)
    assert not (cache / missing).exists()
    assert not list(cache.glob("*.tmp"))

    def download(url, timeout):
        assert url.endswith(f"/resolve/test-pin/{missing}")
        return io.BytesIO(shard)

    monkeypatch.setattr(dataset.urllib.request, "urlopen", download)
    assert dataset.prepare(cache, config.budget_tokens, download=True)["files"] == manifest["files"]


def test_grid_and_single_profiles():
    base = TrainingConfig.from_json(restart.CONFIG)
    candidates, stages = restart.experiment_design("grid", base)
    assert len(candidates) == len({c.candidate_id for c in candidates}) == 17
    first = candidates[0]
    assert (first.global_batch_sequences, first.peak_lr, first.momentum) == (128, 0.0704, 0.9)
    assert (first.grad_clip, first.weight_decay, first.warmup_fraction) == (2.18, 0.0, 200 / 15_259)
    assert {(c.global_batch_sequences, c.peak_lr, c.momentum) for c in candidates[:12]} == set(
        product((32, 64, 128), (0.0704, 0.30), (0.90, 0.98)))
    for c, changes in zip(candidates[12:16], [
        {"grad_clip": 1}, {"weight_decay": 3e-5}, {"warmup_fraction": 0.05},
        {"schedule": "wsd", "stable_fraction": 0.8 - first.warmup_fraction},
    ]):
        assert c == replace(first, candidate_id=c.candidate_id, **changes)
    for c in candidates:
        assert c.momentum > 0 and c.keep_snapshots and c.microbatch_sequences == 32
        for stage in stages:
            sc = tune.stage_config(c, stage)
            assert sc.max_steps * sc.tokens_per_step == stage["budget_tokens"]
    budgets = restart.stage_budgets(candidates, stages)
    assert [row["runs"] for row in budgets] == [17, 2, 1]
    assert sum(row["runs"] * row["tokens_per_run"] for row in budgets) == 16_563_306_496
    fixed, single = restart.experiment_design("single", base)
    assert fixed == [base] and len(single) == 1 and single[0]["stage_id"] == "full"


def write_endpoint(root, cfg, nll):
    steps = tune.expected_snapshot_steps(cfg)
    status = {"status": "budget_complete_target_not_met", "terminal": True, "full_training_recipe_completed": True,
              "expected_snapshot_steps": steps, "config_sha256": cfg.config_sha256, "seed": cfg.seed,
              "candidate_id": cfg.candidate_id, "stage_id": cfg.stage_id, "tokens_seen": cfg.budget_tokens,
              "step": cfg.max_steps, "validation": {"val_nll": nll, "validation_kind": cfg.validation_kind,
              "validation_offset": cfg.validation_offset, "evaluation_tokens": cfg.validation_tokens,
              "tokens_seen": cfg.budget_tokens, "step": cfg.max_steps}}
    tracking = {"complete": True, "training_done": True, "pending": 0, "failed": 0,
                "completed_steps": steps, "completed": len(steps), "config_sha256": cfg.config_sha256}
    run = root / "runs" / cfg.stage_id / cfg.candidate_id
    launch.atomic_json(run / "TRAINING_STATUS.json", status)
    launch.atomic_json(run / "TRACKING_STATUS.json", tracking)


def test_measured_winners_advance(tmp_path):
    root = tmp_path / "campaigns" / restart.GRID_CAMPAIGN
    base = TrainingConfig.from_json(restart.CONFIG)
    manifest = restart.make_plan("grid", root, tmp_path, base, "a" * 40, "b" * 40)
    second = restart.make_plan("grid", root, tmp_path, base, "c" * 40, "b" * 40)
    assert second == manifest
    search, runs = root / "search", root / "runs"
    _, candidates = tune._load_stage(search / "screen")
    # Artificial measurements in a temporary directory exercise selection in both directions.
    # The historical recipe may qualify and the longer tuning horizon may reverse the ranking.
    with pytest.raises(ValueError, match="incomplete"):
        tune.select_stage(search / "screen", runs / "screen", search / "refine")
    for index, cfg in enumerate(candidates):
        write_endpoint(root, cfg, 4 - index / 100)
    tune.select_stage(search / "screen", runs / "screen", search / "refine")
    _, finalists = tune._load_stage(search / "refine")
    assert {c.candidate_id for c in finalists} == {"reference-wsd20pct", "october-recipe"}
    for cfg in finalists:
        write_endpoint(root, cfg, 3.4 if cfg.schedule == "wsd" else 3.5)
    tune.select_stage(search / "refine", runs / "refine", search / "full")
    _, (winner,) = tune._load_stage(search / "full")
    assert winner.candidate_id == "reference-wsd20pct" and winner.schedule == "wsd"
    assert (winner.validation_kind, winner.validation_offset, winner.validation_tokens) == ("benchmark", 0, 10_485_760)
    assert winner.budget_tokens == 10_255_073_280 and not winner.stop_at_target
