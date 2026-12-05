"""Train one matched Tiny Shakespeare MuonH seed on one Google TPU device."""
import argparse
import copy
import importlib.metadata
import json
import math
import os
from pathlib import Path
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / "2026-12-04_scale_optimizers"
ADAMH = HERE.parent / "2026-12-04_adamh"
sys.path.insert(0, str(PARENT))
sys.path.insert(0, str(ADAMH))

import experiment as baseline
import analyze as adamh_analysis
from muon import muon_direction
from optimizers import AUX_BETAS, AUX_EPS, AUX_LR, RELATIVE_LR

run = baseline.run
torch = run.torch


def accelerator(backend):
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise RuntimeError("This experiment uses one process and a global batch of 12.")
    torch.set_float32_matmul_precision("highest")
    if backend == "torch-tpu":
        run.runtime.DEVICE = "tpu"
        device = run.runtime.initialize()
        run.runtime.DEVICE = "cpu"  # All reference diagnostics operate on CPU snapshots.
        return device, lambda: None, importlib.metadata.version("torch_tpu")
    os.environ.setdefault("PJRT_DEVICE", "TPU")
    if any(os.environ.get(key) == "1" for key in ("XLA_USE_BF16", "XLA_DOWNCAST_BF16")):
        raise RuntimeError("The matched MuonH protocol requires FP32 tensors.")
    import torch_xla
    import torch_xla.backends as xb
    import torch_xla.runtime as xr
    if xr.device_type() != "TPU":
        raise RuntimeError(f"Expected a TPU PJRT runtime, found {xr.device_type()}.")
    xb.set_mat_mul_precision("highest")
    return torch_xla.device(), torch_xla.sync, importlib.metadata.version("torch_xla")


class MuonH:
    """Use the frozen Muon direction with tensor-only Hyperball guards and LR."""
    def __init__(self, model, radii):
        self.weights = dict(model.named_parameters())
        self.radii = {name: weight.new_tensor(radii[name])
                      for name, weight in self.weights.items() if name in radii}
        self.buffers = {}
        for name, weight in self.weights.items():
            if name in self.radii:
                self.buffers[name] = dict(momentum_buffer=torch.zeros_like(weight))
            else:
                self.buffers[name] = dict(mean=torch.zeros_like(weight),
                                          variance=torch.zeros_like(weight))

    @torch.no_grad()
    def update(self, scalars):
        lr, bias1, bias2_root = scalars.unbind()
        for name, weight in self.weights.items():
            grad = weight.grad
            state = self.buffers[name]
            if name in self.radii:
                direction = muon_direction(grad, state)
                norm = torch.linalg.vector_norm(direction)
                radius = self.radii[name]
                safe_norm = torch.where(norm == 0, torch.ones_like(norm), norm)
                proposal = weight - direction * (lr * (RELATIVE_LR / AUX_LR) * radius / safe_norm)
                pnorm = torch.linalg.vector_norm(proposal)
                safe_pnorm = torch.where(pnorm == 0, torch.ones_like(pnorm), pnorm)
                weight.copy_(torch.where((norm != 0) & (pnorm != 0),
                                         proposal * (radius / safe_pnorm), weight))
            else:
                beta1, beta2 = AUX_BETAS
                mean = state["mean"].lerp_(grad, 1 - beta1)
                variance = state["variance"].mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                direction = (mean / bias1) / (variance.sqrt() / bias2_root + AUX_EPS)
                weight.sub_(lr * direction)

    def restore(self, buffers):
        if buffers.keys() != self.buffers.keys():
            raise ValueError("Optimizer parameter names differ in the saved checkpoint.")
        for name, saved in buffers.items():
            if saved.keys() != self.buffers[name].keys():
                raise ValueError(f"Optimizer buffers differ for {name}.")
            for key, tensor in saved.items():
                self.buffers[name][key].copy_(tensor)


def step_scalars(step, device):
    # Transfer once as an input, so the changing schedule is not baked into each XLA graph.
    lr = run.previous.lr_at(step, run.ADAM, run.SCHEDULE)
    b1, b2 = AUX_BETAS
    return torch.tensor((lr, 1 - b1 ** (step + 1), math.sqrt(1 - b2 ** (step + 1))),
                        dtype=torch.float32).to(device)


def eval_batches(data, windows=64):
    # Full 64-character contexts, followed by the complete short tail. The -1
    # targets in right-padding are ignored by the frozen model's cross-entropy.
    size = windows * 64
    targets = len(data) - 1
    padded = ((targets + size - 1) // size) * size
    ids = torch.from_numpy(data.astype("int64"))
    x = torch.zeros(padded, dtype=torch.long)
    y = torch.full((padded,), -1, dtype=torch.long)
    x[:targets], y[:targets] = ids[:-1], ids[1:]
    return x.reshape(-1, windows, 64), y.reshape(-1, windows, 64), targets


@torch.no_grad()
def full_eval(model, batches, device, mark):
    x, y, total = batches
    losses, correct = [], []
    for xb, yb in zip(x, y):
        yb = yb.to(device)
        logits, loss = model(xb.to(device), yb)
        losses.append(loss * (yb != -1).sum())
        correct.append((logits.argmax(-1) == yb).sum())
        mark()
    loss = torch.stack(losses).sum().item() / total
    accuracy = torch.stack(correct).sum().item() / total
    if not math.isfinite(loss):
        raise FloatingPointError("Nonfinite full-split loss")
    return dict(loss_nats_per_character=loss, perplexity=math.exp(loss),
                next_character_accuracy=accuracy, evaluated_targets=total)


def measure(model, cpu_model, batches, data, seed, step, radii, device, mark):
    model.eval()
    try:
        row = {name: full_eval(model, split, device, mark) for name, split in batches.items()}
    finally:
        model.train()
    snapshot = run.runtime.cpu_tree(model.state_dict())
    cpu_model.load_state_dict(snapshot)
    row.update(step=step, validation_loss=row["validation"]["loss_nats_per_character"],
               train_sample_loss=run.base.sampled_loss(cpu_model, data["train"]),
               alpha=run.base.spectrum(snapshot))
    spectra, layers = adamh_analysis.spectrum_rows(seed, step, row["alpha"])
    for layer, matrix in zip(layers, row["alpha"]["matrices"]):
        if layer["valid"] and layer["N"] != matrix["fits"][0]["M"]:
            raise ValueError("Expected the number of fitted eigenvalues to equal M.")
    row.update(alpha_confidence_k_over_M=spectra["alpha_confidence_k_over_n"],
               alpha_k_over_M=spectra["alpha_k_over_n"], valid_layer_fits=spectra["valid_fits"])
    norms = {name: torch.linalg.vector_norm(snapshot[name]).item() for name in radii}
    row["projection_frobenius_norms"] = norms
    row["max_relative_norm_error"] = max(abs(norms[name] / radii[name] - 1) for name in radii)
    if not row["max_relative_norm_error"] < 1e-5:
        raise FloatingPointError(f"Hyperball radius drift at update {step}")
    return row, snapshot


def save_spectra(folder, snapshot, radii, step):
    spectra = {}
    for name in radii:
        weight = snapshot[name].double()
        values = torch.linalg.svdvals(weight).square()
        trace = values.sum().item()
        normalized = (values / trace).tolist()
        normalized.extend([0.0] * (weight.shape[1] - len(normalized)))
        spectra[name] = dict(shape=list(weight.shape), trace=trace, eigenvalues_descending=normalized)
    run.base.write_json(folder / f"spectra-{step}.json", dict(step=step, matrices=spectra,
                        normalization="eigenvalues of W.T W / trace(W.T W)"))


def train(args, folder):
    began = time.monotonic()
    deadline = began + args.hours * 3600 if args.hours is not None else math.inf
    run.runtime.DEVICE = "cpu"
    data = run.base.load_data(baseline.SOURCE / "data/input.txt")
    cpu_model, _, rng = run.previous.setup(args.seed, run.ADAM)
    archive = json.loads((ADAMH / "runs" / f"seed_{args.seed}" / "execution.json").read_text())
    initial = run.weights_digest(cpu_model)
    if initial != archive["initial_weights_sha256"]:
        raise ValueError("CPU initialization differs from the matched archived seed.")
    radii = {name: torch.linalg.vector_norm(p.detach()).item() for name, p in cpu_model.named_parameters()
             if baseline._BLOCK_WEIGHT.fullmatch(name)}
    if len(radii) != 16 or cpu_model.config.dropout != 0:
        raise ValueError("Expected 16 fixed-radius matrices and zero dropout.")

    device, mark, version = accelerator(args.backend)
    model = copy.deepcopy(cpu_model).to(device)
    model.lm_head.weight = model.transformer.wte.weight
    optimizer = MuonH(model, radii)
    batches = {name: eval_batches(values) for name, values in data.items()}
    files = [Path(__file__), Path(baseline.__file__), PARENT / "optimizers.py", PARENT / "muon.py",
             Path(adamh_analysis.__file__), Path(run.__file__), Path(run.previous.__file__),
             Path(run.base.__file__), run.base.SOURCE / "common.py", run.base.SOURCE / "vendor/model.py"]
    identity = dict(arm="muonh", seed=args.seed, initialization=initial, corpus=run.base.INPUT_SHA,
                    backend=args.backend, backend_version=version, torch_version=str(torch.__version__),
                    sources={str(p.relative_to(HERE.parent)): run.base.sha(p) for p in files})
    checkpoint = folder / "last.pt"
    progress = dict(step=0, best_step=None, best_loss=None, best_weights=None)
    resumed = checkpoint.exists()
    if resumed:
        record = torch.load(checkpoint, map_location="cpu", weights_only=False)
        # The original step-limited trainer used the same optimizer, LR schedule,
        # input stream and checkpoint format. Only its own driver hash may differ.
        old_sources = dict(identity["sources"])
        old_sources[str(Path(__file__).relative_to(HERE.parent))] = (
            "8f584c7588c01976f54d54d7764b9917605c9012b870e8f2001050e8e54a5922")
        if record["identity"] not in (identity, dict(identity, sources=old_sources)):
            raise ValueError("Saved state differs in seed, backend, corpus, code or initialization.")
        model.load_state_dict(record["model"])
        optimizer.restore(record["optimizer"])
        run.base.restore_rng(record["rng"], rng)
        progress = record["progress"]
        if args.steps is not None and progress["step"] > args.steps:
            raise ValueError("Requested target is earlier than the saved step.")
        del record
    elif (folder / "progress.json").exists():
        raise FileNotFoundError("Missing last.pt for existing run.")
    else:
        run.base.write_json(folder / "design.json", dict(identity=identity, architecture=run.base.ARCHITECTURE,
            schedule=dict(run.SCHEDULE, max_steps=args.steps), batch_size=12, context_length=64,
            sampling="Uniform training-window starts, drawn independently with replacement.",
            split_lengths={name: len(part) for name, part in data.items()}, initial_projection_norms=radii))
    mark()
    stopping = False

    def request_stop(_signum, _frame):
        nonlocal stopping
        stopping = True

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, request_stop)
    metrics = folder / "metrics"
    metrics.mkdir(exist_ok=True)
    healthy = torch.ones((), dtype=torch.bool, device=device)
    start = progress["step"]
    print(f"MuonH seed {args.seed} on {args.backend} {device}, starting at {start}, "
          f"hours={args.hours}, step_limit={args.steps}", flush=True)
    while True:
        step = progress["step"]
        cpu_weights = None
        targets_seen = step * 12 * 64
        passes = targets_seen / (len(data["train"]) - 1)
        on_grid = step % run.SCHEDULE["eval_every"] == 0
        if not resumed and on_grid:
            row, cpu_weights = measure(model, cpu_model, batches, data, args.seed, step, radii, device, mark)
            row.update(target_characters_seen=targets_seen, equivalent_corpus_passes=passes)
            if step:
                row.update(lr=run.previous.lr_at(step - 1, run.ADAM, run.SCHEDULE),
                           last_minibatch_loss=loss.item(), gradient_norm_before_clip=norm.item())
                if progress["best_loss"] is None or row["validation_loss"] < progress["best_loss"]:
                    progress.update(best_step=step, best_loss=row["validation_loss"], best_weights=cpu_weights)
            if step % 20_000 == 0:
                save_spectra(folder, cpu_weights, radii, step)
            run.base.write_json(metrics / f"{step:08d}.json", row)
            print(f"Step {step} validation perplexity {row['validation']['perplexity']:.5f}", flush=True)
        # Check after diagnostics as they count toward the same clock budget.
        stop_reason = None
        if args.steps is not None and step >= args.steps:
            stop_reason = "step_limit"
        elif stopping:
            stop_reason = "signal"
        elif time.monotonic() >= deadline:
            stop_reason = "time_limit"
        if stop_reason or (not resumed and step % run.SCHEDULE["checkpoint_every"] == 0):
            if step > start and not healthy.item():
                raise FloatingPointError(f"Nonfinite loss or gradient before checkpoint {step}")
            if cpu_weights is None:
                cpu_weights = run.runtime.cpu_tree(model.state_dict())
            # This checkpoint is the transaction boundary: an interrupted write
            # leaves the preceding model, moments, RNG, best model and step intact.
            payload = dict(identity=identity, model=cpu_weights,
                           optimizer=run.runtime.cpu_tree(optimizer.buffers),
                           rng=run.base.rng_state(rng), progress=progress)
            temporary = checkpoint.with_suffix(".tmp")
            torch.save(payload, temporary)
            temporary.replace(checkpoint)
            elapsed = time.monotonic() - began
            last_evaluated = step - step % run.SCHEDULE["eval_every"]
            status = dict(step=step, target_steps=args.steps, budget_hours=args.hours,
                segment_start_step=start, elapsed_seconds=elapsed, stop_reason=stop_reason,
                completed=stop_reason in ("step_limit", "time_limit"),
                seed=args.seed, backend=args.backend, steps_per_second=(step - start) / max(1e-9, elapsed),
                target_characters_seen=targets_seen, equivalent_corpus_passes=passes,
                last_scheduled_evaluation=last_evaluated,
                best_step=progress["best_step"], best_validation_loss=progress["best_loss"])
            run.base.write_json(folder / "progress.json", status)
        if stop_reason:
            print(f"Saved step {step} ({stop_reason}). Last scheduled measurement: {last_evaluated}.", flush=True)
            break
        resumed = False
        x, y = run.base.batch(data["train"], rng)
        model.zero_grad(set_to_none=True)
        _, loss = model(x.to(device), y.to(device))
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), run.SCHEDULE["grad_clip"], foreach=False)
        healthy.logical_and_(torch.isfinite(loss.detach()) & torch.isfinite(norm.detach()))
        optimizer.update(step_scalars(step, device))
        progress["step"] += 1
        mark()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("xla", "torch-tpu"), default="xla")
    parser.add_argument("--seed", type=int, choices=run.SEEDS, default=1340)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--hours", type=float, help="Wall-clock budget per invocation, including diagnostics.")
    parser.add_argument("--steps", type=int, help="Optional absolute step limit (default 200000 without --hours).")
    args = parser.parse_args()
    if args.hours is not None and (not math.isfinite(args.hours) or args.hours <= 0):
        parser.error("--hours must be finite and positive.")
    if args.steps is None and args.hours is None:
        args.steps = 200_000
    if args.steps is not None and (args.steps <= 0 or args.steps % run.SCHEDULE["eval_every"]):
        parser.error("Target steps must be a positive multiple of 500.")
    args.state.mkdir(parents=True, exist_ok=True)
    with run.previous.lock(args.state / "run.lock"):
        train(args, args.state)
