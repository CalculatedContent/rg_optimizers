"""Check tensor-only MuonH, fixed-shape evaluation and checkpoint replay on CPU."""
import argparse
import copy
import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import train

torch = train.torch
run = train.run


def apply(model, optimizer, x, y, step, device, mark):
    model.zero_grad(set_to_none=True)
    loss = model(x.to(device), y.to(device))[1]
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=False)
    optimizer.param_groups[0]["lr"] = run.previous.lr_at(step, run.ADAM, run.SCHEDULE)
    optimizer.step()
    mark()


def check_device(device, mark):
    run.runtime.DEVICE = "cpu"
    data = run.base.load_data(train.baseline.SOURCE / "data/input.txt")
    reference, archived_optimizer, rng, _ = train.baseline.setup("muonh", 1340)
    actual = copy.deepcopy(reference).to(device)
    actual.lm_head.weight = actual.transformer.wte.weight
    radii = {name: p.detach().norm().item() for name, p in reference.named_parameters()
             if train.baseline._BLOCK_WEIGHT.fullmatch(name)}
    assert len(radii) == 16
    archived = json.loads((train.ADAMH / "runs/seed_1340/execution.json").read_text())
    digest = run.weights_digest(reference)
    assert digest == archived["initial_weights_sha256"], (digest, archived["initial_weights_sha256"])
    if device.type == "cpu":
        # Exercise the reporting path with real WeightWatcher fits and real
        # held-out targets, using short splits only in this smoke test.
        short = {key: values[:813] for key, values in data.items()}
        batches = {key: train.eval_batches(values, windows=12) for key, values in short.items()}
        row, snapshot = train.measure(actual, reference, batches, short, 1340, 0, radii, device, mark)
        assert row["step"] == 0 and len(row["alpha"]["matrices"]) == 18
        assert set(snapshot) == set(reference.state_dict())
        assert 0 <= row["valid_layer_fits"] <= 18 and row["max_relative_norm_error"] < 1e-5
        assert "alpha_confidence_k_over_M" in row and "alpha_k_over_M" in row
        for split in short:
            assert row[split]["evaluated_targets"] == 812
            assert row[split]["perplexity"] > 1
        print(f"PASS: archived initialization {digest}, full measurement with 18 WeightWatcher rows.")
    optimizer = train.MuonH(actual, radii)
    # At zero gradient no projection may move.
    for p in actual.parameters():
        p.grad = torch.zeros_like(p)
    optimizer.step()
    mark()
    for name, weight in actual.named_parameters():
        torch.testing.assert_close(weight.detach().cpu(), reference.get_parameter(name),
                                   atol=0, rtol=0)
    # Reset both trajectories to update zero after the no-op guard check.
    optimizer = train.MuonH(actual, radii)
    for step in range(3):
        x, y = run.base.batch(data["train"], rng)
        archived_optimizer.zero_grad(set_to_none=True)
        reference(x, y)[1].backward()
        torch.nn.utils.clip_grad_norm_(reference.parameters(), 1.0, foreach=False)
        for group in archived_optimizer.param_groups:
            group["lr"] = run.previous.lr_at(step, run.ADAM, run.SCHEDULE)
        archived_optimizer.step()
        apply(actual, optimizer, x, y, step, device, mark)
    for name, param in actual.named_parameters():
        torch.testing.assert_close(param.detach().cpu(), reference.get_parameter(name),
                                   atol=5e-6, rtol=2e-5)

    # Rehydrate the same parameter order / moments / generator from disk and
    # verify that the next batch and the following training update are identical.
    rng_state = run.base.rng_state(rng)
    with tempfile.TemporaryDirectory() as temporary:
        file = Path(temporary) / "state.pt"
        torch.save(dict(model=run.runtime.cpu_tree(actual.state_dict()),
                        optimizer=run.runtime.cpu_tree(optimizer.state_dict()), rng=rng_state), file)
        record = torch.load(file, map_location="cpu", weights_only=False)
    restored = copy.deepcopy(reference).to(device)
    restored.lm_head.weight = restored.transformer.wte.weight
    restored.load_state_dict(record["model"])
    second = train.MuonH(restored, list(radii))
    second.load_state_dict(record["optimizer"])
    next_rng = torch.Generator()
    run.base.restore_rng(record["rng"], next_rng)
    x, y = run.base.batch(data["train"], rng)
    xx, yy = run.base.batch(data["train"], next_rng)
    assert torch.equal(x, xx) and torch.equal(y, yy)
    apply(actual, optimizer, x, y, 3, device, mark)
    apply(restored, second, xx, yy, 3, device, mark)
    for key, p in actual.named_parameters():
        torch.testing.assert_close(p.detach().cpu(), restored.get_parameter(key).detach().cpu(),
                                   rtol=0., atol=0.)

    reference.load_state_dict(run.runtime.cpu_tree(actual.state_dict()))
    actual.eval()
    for targets in (1, 64, 65, 768, 769, 1599):
        part = np.array(data["validation"][:targets + 1])
        expected = run.base.full_eval(reference, part)
        got = train.full_eval(actual, train.eval_batches(part, windows=12), device, mark)
        assert got["evaluated_targets"] == expected["evaluated_targets"] == targets
        assert abs(expected["loss_nats_per_character"] - got["loss_nats_per_character"]) < 3e-5
        assert abs(expected["next_character_accuracy"] - got["next_character_accuracy"]) < 1e-9
    print("PASS: frozen MuonH parity, zero-gradient guards, model/moments/RNG replay, full-split tails.")


def check_time_limit():
    # Exercise the real train/save/restore path. Advance the wall clock by one
    # second per training batch so the stop lands between spectral evaluations.
    original_batch = run.base.batch
    clock = [0.0]

    def timed_batch(*args):
        clock[0] += 1
        return original_batch(*args)

    data = run.base.load_data(train.baseline.SOURCE / "data/input.txt")
    short = {name: values[:813] for name, values in data.items()}
    args = SimpleNamespace(backend="xla", seed=1340, hours=2/3600, steps=None)
    with (tempfile.TemporaryDirectory() as tmp,
          patch.object(train, "time", SimpleNamespace(monotonic=lambda: clock[0])),
          patch.object(train, "accelerator", return_value=(torch.device("cpu"), lambda: None, "test")),
          patch.object(run.base, "batch", timed_batch),
          patch.object(run.base, "load_data", return_value=short)):
        folder = Path(tmp)
        train.train(args, folder)
        report = json.loads((folder / "progress.json").read_text())
        assert report["step"] == 2 and report["stop_reason"] == "time_limit" and report["completed"]
        assert report["target_steps"] is None and report["last_scheduled_evaluation"] == 0
        assert report["target_characters_seen"] == 2 * 768
        assert report["equivalent_corpus_passes"] == 2 * 768 / 812
        originals = list((folder / "metrics").glob("*.json"))
        assert len(originals) == 1
        original = originals[0].read_bytes()
        state = folder / "last.pt"
        saved = torch.load(state, map_location="cpu", weights_only=False)
        key = str(Path(train.__file__).relative_to(train.HERE.parent))
        del saved["identity"]["sources"]["optimizers/muonh/muonh/__init__.py"]
        saved["identity"]["sources"][key] = "8f584c7588c01976f54d54d7764b9917605c9012b870e8f2001050e8e54a5922"
        torch.save(saved, state)
        args.steps = 3  # With both limits the absolute step cap wins this segment.
        train.train(args, folder)
        report = json.loads((folder / "progress.json").read_text())
        assert report["step"] == 3 and report["stop_reason"] == "step_limit"
        assert report["segment_start_step"] == 2 and report["target_characters_seen"] == 3 * 768
        assert originals[0].read_bytes() == original
        result = torch.load(state, map_location="cpu", weights_only=False)
        assert result["identity"]["sources"][key] == run.base.sha(train.__file__)
        assert not torch.equal(result["rng"]["train_rng"], saved["rng"]["train_rng"])
    print("PASS: timed off-grid save, old trainer identity resume, exposure and step limit.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xla-cpu", action="store_true", help="Also exercise PJRT compilation on a CPU.")
    args = parser.parse_args()
    if args.xla_cpu:
        # PyTorch creates autograd's device queues on the first backward call.
        # Register and initialize XLA before even the CPU reference backward.
        os.environ["PJRT_DEVICE"] = "CPU"
        import torch_xla
        xla_device = torch_xla.device()
    check_device(torch.device("cpu"), lambda: None)
    check_time_limit()
    if args.xla_cpu:
        check_device(xla_device, torch_xla.sync)
