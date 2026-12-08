"""Standard Muon, matched frozen November Shakespeare protocol, one seed."""
import contextlib
import csv
import io
import json
import math
import os
import random
import re
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import weightwatcher as ww

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "2026-11-24_five_seeds"
sys.path.insert(0, str(SOURCE))
import run_additional_seed as frozen
from graft import _BLOCK_WEIGHT

run = frozen.run
SEED = 1340
MUON_LR = 0.02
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
        self.muon = torch.optim.Muon(blocks, lr=MUON_LR, momentum=0.95,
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


def split_matrices(state):
    for name, w in state.items():
        if not _BLOCK_WEIGHT.fullmatch(name):
            continue
        if name.endswith("attn.c_attn.weight"):
            assert w.shape == (384, 128), (name, w.shape)
            for role, part in zip(("Q", "K", "V"), w.chunk(3, dim=0)):
                yield name.replace("c_attn.weight", role + ".weight"), role, part
        elif name.endswith("attn.c_proj.weight"):
            yield name, "O", w
        elif name.endswith("mlp.c_fc.weight"):
            yield name, "MLP_IN", w
        elif name.endswith("mlp.c_proj.weight"):
            yield name, "MLP_OUT", w


def spectral_metrics(w, generator):
    w = w.detach().cpu().double()
    eigen = torch.linalg.svdvals(w).square()
    shuffled = w.flatten()[torch.randperm(w.numel(), generator=generator)].reshape(w.shape)
    null = torch.linalg.svdvals(shuffled).square()
    def metrics(e):
        p = e / e.sum().clamp_min(1e-30)
        return dict(eigenvalues=e.tolist(), normalized_variance=float(e.var(unbiased=False) / e.mean().square().clamp_min(1e-30)),
                    effective_rank=float(torch.exp(-(p * p.clamp_min(1e-30).log()).sum())))
    return metrics(eigen), metrics(null)


def examine(model, data, step):
    row = ORIGINAL_EXAMINE(model, data, step)
    row["train"] = run.base.full_eval(model, data["train"])
    row["test"] = run.base.full_eval(model, data["test"])
    state = model.state_dict()
    rng = (torch.get_rng_state(), np.random.get_state(), random.getstate())
    generator = torch.Generator().manual_seed(SEED + 100000 + step)
    records = []
    try:
        for name, role, w in split_matrices(state):
            m = torch.nn.Sequential(torch.nn.Linear(w.shape[1], w.shape[0], bias=False))
            with torch.no_grad():
                m[0].weight.copy_(w.detach().cpu())
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                frame = ww.WeightWatcher(m).analyze()
            fits = json.loads(frame.to_json(orient="records"))
            observed, shuffled = spectral_metrics(w, generator)
            records.append(dict(matrix=name, role=role, shape=list(w.shape),
                                fits=fits, spectrum=observed, shuffled_spectrum=shuffled))
    finally:
        torch.set_rng_state(rng[0])
        np.random.set_state(rng[1])
        random.setstate(rng[2])
    assert len(records) == 24
    destination = OUT / "split_spectra"
    destination.mkdir(parents=True, exist_ok=True)
    run.base.write_json(destination / f"step_{step:06d}.json", dict(step=step, matrices=records))
    row["split_alpha"] = [dict(matrix=r["matrix"], role=r["role"], shape=r["shape"], fits=r["fits"])
                          for r in records]
    return row


def summarize():
    raw = []
    for path in sorted((OUT / "split_spectra").glob("step_*.json")):
        snapshot = json.loads(path.read_text())
        for m in snapshot["matrices"]:
            fits = m["fits"]
            f = fits[0] if len(fits) == 1 else {}
            a, k, M = f.get("alpha"), f.get("num_pl_spikes"), f.get("M")
            valid = f.get("status") == "success" and all(isinstance(x, (int,float)) and math.isfinite(x) for x in (a,k,M)) and 0 < k <= M
            raw.append(dict(seed=SEED, step=snapshot["step"], matrix=m["matrix"], role=m["role"],
                            alpha=a, k=k, M=M, D=f.get("D"), status=f.get("status"),
                            k_over_M=k/M if valid else None, xmin=f.get("xmin"), xmax=f.get("xmax"),
                            normalized_variance=m["spectrum"]["normalized_variance"],
                            shuffled_normalized_variance=m["shuffled_spectrum"]["normalized_variance"],
                            effective_rank=m["spectrum"]["effective_rank"],
                            shuffled_effective_rank=m["shuffled_spectrum"]["effective_rank"]))
    if not raw:
        return
    def write(path, rows):
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)
    write(OUT / "individual_matrices.csv", raw)
    summary = []
    for step in sorted(set(r["step"] for r in raw)):
        for role in ("Q", "K", "V", "O", "MLP_IN", "MLP_OUT", "ALL"):
            rows = [r for r in raw if r["step"] == step and (role == "ALL" or r["role"] == role)]
            valid = [r for r in rows if r["k_over_M"] is not None]
            weight = sum(r["k_over_M"] for r in valid)
            summary.append(dict(step=step, role=role, n_matrices=len(rows), n_valid=len(valid),
                                alpha_kM=sum(r["alpha"]*r["k_over_M"] for r in valid)/weight if weight else None,
                                alpha_mean=sum(r["alpha"] for r in valid)/len(valid) if valid else None,
                                mean_tail_fraction=weight/len(valid) if valid else None,
                                weighted_rms_from_2=math.sqrt(sum((r["alpha"]-2)**2*r["k_over_M"] for r in valid)/weight) if weight else None))
    write(OUT / "role_summary.csv", summary)


def main():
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
                  projection_peak_lr=MUON_LR, momentum=0.95, nesterov=True, ns_steps=5,
                  weight_decay=0.0, adamw_peak_lr=ADAM_LR, adamw_betas=run.ADAM["betas"],
                  lr_selection="One fixed untuned pilot; no test-based selection.")},
                  source_sha256=run.base.sha(Path(__file__)),
                  initial_weights_sha256=run.weights_digest(model),
                  evaluation="Full train, validation and test every 500; checkpoint selection by validation only.",
                  spectrum="Original packed WW fits plus split Q,K,V and other block matrices; ESD and entry-shuffled null.")
    run.base.write_json(OUT / "design.json", design)
    with patch.object(run, "setup", setup), patch.object(run, "ARMS", (ARM,)):
        run.preflight(data)
        try:
            with patch.object(run, "examine", examine):
                run.trial(OUT, data, ARM, SEED, run.SCHEDULE, run.SCHEDULE["max_steps"], run.base.sha(OUT / "design.json"))
        finally:
            summarize()
    result = json.loads((OUT / ARM / f"seed_{SEED}" / "result.json").read_text())
    assert result["completed"] and [r["step"] for r in result["history"]] == list(range(0, 20001, 500))
    print("Muon trajectory complete.", flush=True)


if __name__ == "__main__":
    main()
