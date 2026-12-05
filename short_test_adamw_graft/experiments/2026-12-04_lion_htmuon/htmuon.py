"""HTMuon for the frozen Tiny Shakespeare model (Pang et al., Algorithm 1)."""
import math

import torch

from optimizers import AUX_BETAS, AUX_EPS, AUX_LR, adam_direction


MATRIX_LR = 0.02
MOMENTUM = 0.95
POWER = 0.125


class HTMuon(torch.optim.Optimizer):
    """Apply an exact singular-value power to block momentum, and Adam elsewhere."""

    def __init__(self, projections, others):
        matrices = list(projections)
        if not matrices or any(weight.ndim != 2 for weight in matrices):
            raise ValueError("HTMuon needs a nonempty set of 2-D block projections")
        groups = [
            dict(params=matrices, matrix=True, lr_scale=1.0),
            dict(params=list(others), matrix=False, lr_scale=AUX_LR / MATRIX_LR),
        ]
        super().__init__(groups, dict(lr=MATRIX_LR, weight_decay=0.0))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            # The frozen scheduler writes its base rate to every parameter group.
            lr = group["lr"] * group["lr_scale"]
            for weight in group["params"]:
                grad = weight.grad
                if grad is None:
                    continue
                state = self.state[weight]
                if group["matrix"]:
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(grad)
                    momentum = state["momentum_buffer"].lerp_(grad, 1 - MOMENTUM)
                    left, singular_values, right_t = torch.linalg.svd(
                        momentum, full_matrices=False
                    )
                    direction = (left * singular_values.pow(POWER)) @ right_t
                    rows, cols = weight.shape
                    scale = math.sqrt(max(1.0, rows / cols))
                else:
                    direction = adam_direction(grad, state)
                    scale = 1.0
                if group["weight_decay"]:
                    weight.mul_(1 - lr * group["weight_decay"])
                weight.add_(direction, alpha=-lr * scale)
        return loss


def make_htmuon(projections, others):
    recipe = dict(
        optimizer="HTMuon",
        peak_lr=MATRIX_LR,
        matrix_momentum=MOMENTUM,
        singular_value_power=POWER,
        nesterov=False,
        singular_value_transform="Exact reduced SVD of EMA momentum at every step",
        rectangular_scale="sqrt(max(1, rows / cols))",
        projected_matrices=sorted(projections),
        auxiliary="Adam",
        auxiliary_peak_lr=AUX_LR,
        auxiliary_betas=list(AUX_BETAS),
        auxiliary_eps=AUX_EPS,
        weight_decay=0.0,
        reference="https://aclanthology.org/2026.findings-acl.1819/",
    )
    return HTMuon(projections.values(), others), recipe
