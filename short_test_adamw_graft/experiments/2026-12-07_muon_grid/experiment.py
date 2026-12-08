"""Matched 25-trial standard Muon hyperparameter grid on the frozen November Shakespeare benchmark."""
import argparse
import json
import sys
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "2026-11-24_five_seeds"
sys.path.insert(0, str(SOURCE))
import run_additional_seed as frozen
from graft import _BLOCK_WEIGHT

run = frozen.run
SEED = 1340
MUON_LR = 0.02
MUON_MOMENTUM = 0.95
LR_CHOICES = ('0.005', '0.01', '0.02', '0.04', '0.08')
MOMENTUM_CHOICES = ('0.85', '0.90', '0.95', '0.97', '0.99')
ADAM_LR = run.ADAM["peak_lr"]
ARM = "muon"
OUT = ROOT / "runs" / f"seed_{SEED}"
ORIGINAL_EXAMINE = run.examine
ORIGINAL_SETUP = run.setup


class MuonAdam:
    """Native Muon for the 16 block matrices; AdamW for other parameters."""
    def __init__(self, model):
        blocks = [p for n, p in model.named_parameters() if _BLOCK_WEIGHT.fullmatch(n)]
        other = [p for n, p in model.named_parameters() if not _BLOCK_WEIGHT.fullmatch(n)]
        assert len(blocks) == 16 and all(p.ndim == 2 for p in blocks)
        assert len(blocks) + len(other) == len(list(model.parameters()))
        self.muon = torch.optim.Muon(blocks, lr=MUON_LR, momentum=MUON_MOMENTUM,
                                     nesterov=True, ns_steps=5, weight_decay=0.0)
        self.adam = torch.optim.AdamW(other, lr=ADAM_LR, betas=tuple(run.ADAM["betas"]),
                                     eps=1e-8, weight_decay=0.0, fused=False, foreach=False)

    @property
    def param_groups(self):
        return self.muon.param_groups + self.adam.param_groups

    def zero_grad(self, set_to_none=True):
        self.muon.zero_grad(set_to_none=set_to_none)
        self.adam.zero_grad(set_to_none=set_to_none)

    def step(self):
        # The frozen scheduler sets every group's LR to the Muon LR.
        # Restore the original AdamW schedule for non-Muon parameters.
        for group in self.adam.param_groups:
            group["lr"] = self.muon.param_groups[0]["lr"] * ADAM_LR / MUON_LR
        self.muon.step()
        self.adam.step()

    def state_dict(self):
        return dict(muon=self.muon.state_dict(), adam=self.adam.state_dict())

    def load_state_dict(self, state):
        self.muon.load_state_dict(state["muon"])
        self.adam.load_state_dict(state["adam"])


def setup(arm, seed):
    assert arm == ARM
    model, _, rng = run.previous.setup(seed, run.ADAM)
    return model, MuonAdam(model), rng, dict(optimizer="Muon+AdamW", peak_lr=MUON_LR)



def examine(model, data, step):
    # Reuse the unmodified, version-pinned WeightWatcher analysis.
    row = ORIGINAL_EXAMINE(model, data, step)
    row["train"] = run.base.full_eval(model, data["train"])
    row["test"] = run.base.full_eval(model, data["test"])
    # Preserve weights for any future post-hoc analysis; no custom spectral calculations.
    directory = OUT / "weights"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"step_{step:06d}.pt"
    temp = path.with_suffix(".tmp")
    torch.save(run.runtime.cpu_tree(model.state_dict()), temp)
    temp.replace(path)
    return row


def main():
    global MUON_LR, MUON_MOMENTUM, OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lr', required=True, choices=LR_CHOICES)
    parser.add_argument('--momentum', required=True, choices=MOMENTUM_CHOICES)
    args = parser.parse_args()
    MUON_LR, MUON_MOMENTUM = float(args.lr), float(args.momentum)
    OUT = ROOT / 'runs' / f'lr_{args.lr}_m_{args.momentum}' / f'seed_{SEED}'
    print(f'Muon grid: lr={MUON_LR} momentum={MUON_MOMENTUM} seed={SEED}', flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    frozen.verify()
    run.runtime.DEVICE = "cpu"
    run.runtime.initialize()
    data = run.base.load_data(SOURCE / "data/input.txt")
    reference, _, ref_rng, _ = ORIGINAL_SETUP("adamw", SEED)
    model, _, rng, _ = setup(ARM, SEED)
    assert run.weights_digest(reference) == run.weights_digest(model)
    assert torch.equal(ref_rng.get_state(), rng.get_state())
    design = run.design()
    design.update(arms=[ARM], seeds=[SEED], recipes={ARM: dict(optimizer="torch.optim.Muon",
                  projection_peak_lr=MUON_LR, momentum=MUON_MOMENTUM, nesterov=True, ns_steps=5,
                  weight_decay=0.0, adamw_peak_lr=ADAM_LR, adamw_betas=run.ADAM["betas"],
                  lr_selection="25-trial matched learning-rate by momentum grid; select by minimum full validation perplexity, never test or alpha.")},
                  grid=dict(lr=args.lr, momentum=args.momentum, seed=SEED, selection="minimum validation loss"),
                  source_sha256=run.base.sha(Path(__file__)),
                  initial_weights_sha256=run.weights_digest(model),
                  evaluation="Full train, validation and test every 500; checkpoint selection by validation only.",
                  spectrum="Original unmodified WeightWatcher 0.7.7 fits per matrix, including packed QKV. Save weights for optional later analysis.")
    run.base.write_json(OUT / "design.json", design)
    with patch.object(run, "setup", setup), patch.object(run, "ARMS", (ARM,)):
        run.preflight(data)
        with patch.object(run, "examine", examine):
            run.trial(OUT, data, ARM, SEED, run.SCHEDULE, run.SCHEDULE["max_steps"], run.base.sha(OUT / "design.json"))
    result = json.loads((OUT / ARM / f"seed_{SEED}" / "result.json").read_text())
    assert result["completed"] and [r["step"] for r in result["history"]] == list(range(0, 20001, 500))
    assert len(list((OUT / "weights").glob("step_*.pt"))) == 41
    print("Muon trajectory complete.", flush=True)


if __name__ == "__main__":
    main()
