"""MuonH with fixed Frobenius radii for named FP32 projection matrices."""
import math
from collections.abc import Mapping

import torch


def _direction(grad, momentum):
    # Nesterov momentum and five quintic Newton–Schulz steps, as in Muon.
    grad = grad.float()
    momentum.lerp_(grad, 0.05)
    lookahead = torch.lerp(grad, momentum, 0.95)
    tall = lookahead.shape[0] > lookahead.shape[1]
    x = lookahead.T if tall else lookahead
    norm = torch.linalg.vector_norm(x)
    x = x / torch.where(norm == 0, torch.ones_like(norm), norm)
    for _ in range(5):
        gram = x @ x.T
        polynomial = 2.0315 * (gram @ gram) - 4.7750 * gram
        x = 3.4445 * x + polynomial @ x
    return x.T if tall else x


def _scalars(lr, updates, device):
    # Host scalars travel as one tensor input to keep the XLA step graph stable.
    return torch.tensor((lr, 1 - 0.9 ** updates, math.sqrt(1 - 0.99 ** updates)),
                        dtype=torch.float32).to(device).unbind()


class MuonH(torch.optim.Optimizer):
    """Apply MuonH to named matrices and Adam to the model's other parameters.

    Pass a collection of projection names to use their initial Frobenius norms,
    or a mapping from names to reference radii. Parameters must be FP32 on
    one device. The relative matrix step defaults to 6.3 times the Adam LR.

    Example: opt = MuonH(model, ["block.proj.weight"], lr=1e-3).
    After loss.backward(), call opt.step() and opt.zero_grad().
    """
    def __init__(self, model, projections, *, lr=1e-3, relative_lr_multiplier=6.3):
        self.weights = dict(model.named_parameters())
        if isinstance(projections, str):
            raise TypeError("Pass a collection of projection names or a mapping of names to radii.")
        selected = set(projections)
        if not selected or selected.difference(self.weights):
            raise ValueError("Supply at least one projection name, all present in model.named_parameters().")
        if any(self.weights[name].ndim != 2 for name in selected):
            raise ValueError("MuonH requires two-dimensional projection weights.")
        if any(p.dtype != torch.float32 for p in self.weights.values()):
            raise ValueError("MuonH uses FP32 parameters.")
        if len({p.device for p in self.weights.values()}) != 1:
            raise ValueError("Place the model on a single device before constructing MuonH.")
        if not all(math.isfinite(v) and v >= 0 for v in (lr, relative_lr_multiplier)):
            raise ValueError("Learning rates must be finite and nonnegative.")
        super().__init__(self.weights.values(), dict(lr=lr, relative_lr_multiplier=relative_lr_multiplier,
                                                    updates=0))
        for name, weight in self.weights.items():
            state = self.state[weight]
            if name in selected:
                if isinstance(projections, Mapping):
                    value = float(projections[name])
                    if not math.isfinite(value) or value < 0:
                        raise ValueError(f"Invalid Frobenius radius for {name}.")
                    radius = weight.new_tensor(value)
                else:
                    radius = torch.linalg.vector_norm(weight.detach())
                state.update(radius=radius, momentum_buffer=torch.zeros_like(weight))
            else:
                state.update(mean=torch.zeros_like(weight), variance=torch.zeros_like(weight), updates=0)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            group["updates"] += 1
            updates = group["updates"]
            lr, bias1, bias2_root = _scalars(group["lr"], updates, group["params"][0].device)
            for weight in group["params"]:
                grad = weight.grad
                if grad is None:
                    continue
                state = self.state[weight]
                if "radius" in state:
                    direction = _direction(grad, state["momentum_buffer"])
                    norm = torch.linalg.vector_norm(direction)
                    radius = state["radius"]
                    safe_norm = torch.where(norm == 0, torch.ones_like(norm), norm)
                    proposal = weight - direction * (lr * group["relative_lr_multiplier"] * radius / safe_norm)
                    pnorm = torch.linalg.vector_norm(proposal)
                    safe_pnorm = torch.where(pnorm == 0, torch.ones_like(pnorm), pnorm)
                    weight.copy_(torch.where((norm != 0) & (pnorm != 0),
                                             proposal * (radius / safe_pnorm), weight))
                else:
                    state["updates"] += 1
                    b1, b2 = bias1, bias2_root
                    if state["updates"] != updates:
                        _, b1, b2 = _scalars(group["lr"], state["updates"], weight.device)
                    mean = state["mean"].lerp_(grad, 1 - 0.9)
                    variance = state["variance"].mul_(0.99).addcmul_(grad, grad, value=1 - 0.99)
                    direction = (mean / b1) / (variance.sqrt() / b2 + 1e-8)
                    weight.sub_(lr * direction)
        return loss

    @property
    def buffers(self):
        """Named momentum and Adam tensors used by the original Shakespeare checkpoints."""
        return {name: {key: value for key, value in self.state[weight].items()
                       if key in ("momentum_buffer", "mean", "variance")} for name, weight in self.weights.items()}

    @torch.no_grad()
    def restore(self, buffers, *, completed_steps):
        """Import a Shakespeare checkpoint, in which every parameter received a gradient every step."""
        current = self.buffers
        if buffers.keys() != current.keys():
            raise ValueError("Optimizer parameter names differ in the saved checkpoint.")
        for name, saved in buffers.items():
            if saved.keys() != current[name].keys():
                raise ValueError(f"Optimizer buffers differ for {name}.")
            for key, tensor in saved.items():
                if tensor.shape != current[name][key].shape:
                    raise ValueError(f"Optimizer buffer shape differs for {name}.")
                current[name][key].copy_(tensor)
            state = self.state[self.weights[name]]
            if "updates" in state:
                state["updates"] = completed_steps
        self.param_groups[0]["updates"] = completed_steps
