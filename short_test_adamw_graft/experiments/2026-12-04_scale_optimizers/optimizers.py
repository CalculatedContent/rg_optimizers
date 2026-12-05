"""Matched Hyperball experiments for 2-D transformer block projections (CPU FP32)."""
import math

import torch

from kron import kron_direction
from muon import muon_direction

AUX_LR = 0.001
RELATIVE_LR = 0.00630
AUX_BETAS = (0.9, 0.99)
AUX_EPS = 1e-8
NAMES = {"muonh": "MuonH", "kronh": "Kronecker PSGD + Hyperball (homogeneous initialization)"}


def adam_direction(grad, state):
    """The same ordinary Adam recurrence used on auxiliary parameters in AdamH."""
    if not state:
        state.update(step=0, exp_avg=torch.zeros_like(grad), exp_avg_sq=torch.zeros_like(grad))
    state["step"] += 1
    step = state["step"]
    beta1, beta2 = AUX_BETAS
    mean = state["exp_avg"].lerp_(grad, 1 - beta1)
    variance = state["exp_avg_sq"].mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
    denom = variance.sqrt().div_(math.sqrt(1 - beta2 ** step)).add_(AUX_EPS)
    return mean.div(1 - beta1 ** step).div_(denom)


def hyperball_step(weight, direction, radius, rate):
    norm = torch.linalg.vector_norm(direction)
    if norm.item() == 0:
        return
    proposal = weight - direction * (rate * radius / norm)
    proposal_norm = torch.linalg.vector_norm(proposal)
    if proposal_norm.item() != 0:
        weight.copy_(proposal * (radius / proposal_norm))


class MatrixHyperball(torch.optim.Optimizer):
    def __init__(self, arm, matrices, auxiliary, seed):
        if arm not in NAMES:
            raise ValueError(f"Unknown direction {arm!r}")
        self.arm = arm
        groups = [dict(params=list(matrices), hyperball=True), dict(params=list(auxiliary), hyperball=False)]
        super().__init__(groups, dict(lr=AUX_LR, weight_decay=0.0))
        for index, param in enumerate(self.param_groups[0]["params"]):
            if param.ndim != 2 or param.dtype != torch.float32 or param.device.type != "cpu":
                raise ValueError("This experiment requires CPU FP32 matrices.")
            self.state[param]["initial_norm"] = torch.linalg.vector_norm(param.detach())
            if arm == "kronh":
                self.state[param]["kron_seed"] = 1000 * seed + index

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for weight in group["params"]:
                grad = weight.grad
                if grad is None:
                    continue
                state = self.state[weight]
                if group["hyperball"]:
                    compute_direction = muon_direction if self.arm == "muonh" else kron_direction
                    direction = compute_direction(grad, state)
                    rate = group["lr"] * (RELATIVE_LR / AUX_LR)
                    hyperball_step(weight, direction, state["initial_norm"], rate)
                else:
                    direction = adam_direction(grad, state)
                    weight.add_(direction, alpha=-group["lr"])
        return loss


def make_optimizer(arm, matrices, others, seed=0):
    optimizer = MatrixHyperball(arm, matrices.values(), others, seed)
    recipe = dict(optimizer=NAMES[arm], peak_lr=AUX_LR, projection_peak_relative_lr=RELATIVE_LR,
                  matched_setting="Matched AdamH relative rate; preset before the runs.",
                  matrix_momentum=0.95, projected_matrices=sorted(matrices), auxiliary="Adam",
                  auxiliary_betas=list(AUX_BETAS), auxiliary_eps=AUX_EPS, weight_decay=0.0)
    if arm == "muonh":
        recipe.update(nesterov=True, newton_schulz_steps=5, direction_precision="torch.float32",
                      reference="https://arxiv.org/abs/2606.16899")
    else:
        recipe.update(preconditioner_lr=1.0, factor_update_every=1,
                      initial_factors="Identity times the inverse fourth root of the first nonzero gradient's L4 mean norm.",
                      adaptation="Homogeneous factor initialization replaces the absolute floor and -1/32 fourth-moment power in the reference.",
                      whitening_probe_seed_rule="1000 * model seed + matrix index",
                      direction_precision="torch.float32",
                      reference="https://github.com/KellerJordan/modded-nanogpt/pull/316")
    return optimizer, recipe
