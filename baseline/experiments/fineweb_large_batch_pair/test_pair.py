"""Checks for the immutable paired protocol and clipped-fit summary."""
import json
from pathlib import Path
import sys

import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "stock_gpt2_sgdm_december_20261204"))
from config import TrainingConfig
from metrics import fixed_alpha_k_over_m
from optim import make_optimizer
from tune import expected_snapshot_steps


def configuration(arm):
    return TrainingConfig.from_json(HERE / "configs" / (arm + ".json"))


def test_matched_data_and_sampling():
    a, s = configuration("adamw"), configuration("sgdm")
    for field in ("budget_tokens", "seed", "data_seed", "dataset", "model_source_sha256",
                  "validation_tokens", "validation_offset", "microbatch_sequences", "context_length"):
        assert getattr(a, field) == getattr(s, field)
    assert a.seed == 42 and a.microbatch_sequences // 8 == 8
    assert (a.max_steps, a.accumulation_steps, a.warmup_steps) == (19560, 8, 700)
    assert (s.max_steps, s.accumulation_steps, s.warmup_steps) == (78240, 2, 200)
    times = sorted({0, 65536000, 131072000, *range(262144000, 10255073280, 262144000), 10255073280})
    assert len(times) == 43
    for config in (a, s):
        assert [step * config.tokens_per_step for step in expected_snapshot_steps(config)] == times
        assert config.include_embeddings and config.keep_snapshots and not config.stop_at_target
    manifest = HERE.parents[1] / "gpt2_small/speedrun30/data_manifest.json"
    files = json.loads(manifest.read_text())["files"]
    assert sum((v["size"] - 1024) // 2 for k, v in files.items() if "_train_" in k) >= a.budget_tokens + 1


@pytest.mark.parametrize("arm,native", [("adamw", torch.optim.AdamW), ("sgdm", torch.optim.SGD)])
def test_optimizer_matches_native_update(arm, native):
    config = configuration(arm)
    model = torch.nn.Linear(3, 2)
    reference = torch.nn.Linear(3, 2)
    reference.load_state_dict(model.state_dict())
    actual = make_optimizer(model, config)
    options = dict(betas=(.9, .95), eps=1e-8) if arm == "adamw" else dict(momentum=.9)
    expected = native([{"params": [reference.weight], "weight_decay": config.weight_decay},
                       {"params": [reference.bias], "weight_decay": 0.}], lr=config.peak_lr, **options)
    for step in range(3):
        for opt, net in ((actual, model), (expected, reference)):
            opt.zero_grad()
            net(torch.full((4, 3), step + 0.5)).sum().backward()
            for group in opt.param_groups:
                group["lr"] = config.schedule_factor(step) * config.peak_lr
            opt.step()
        for left, right in zip(model.parameters(), reference.parameters()):
            torch.testing.assert_close(left, right)


def test_linear_clipped_tail_weights():
    def row(alpha, k, shape, status="success"):
        return dict(alpha_clip_xmax=alpha, n_tail_clip_xmax=k, shape=shape, clipped_fit_status=status)
    # Weights are 1/4 and 1; orientation and unsuccessful fits cannot change the mean.
    result = fixed_alpha_k_over_m([row(2., 2, [32, 8]), row(4., 8, [8, 32]),
                                   row(8., 9, [8, 32]), row(9., 3, [32, 8], "invalid")])
    assert result["valid_count"] == 2 and result["mean"] == pytest.approx(3.6)
