"""Adam with Hyperball for Transformer projection matrices.

Reference: https://marin.community/blog/2026/05/11/delphi/
"""

import math

import torch


class AdamH(torch.optim.Optimizer):
    """Use AdamH on explicitly marked matrices and Adam on all other parameters.

    Each group must specify a boolean `hyperball`. Schedulers set the ordinary
    Adam learning rate through `lr`. The effective matrix learning rate equals
    that rate times `relative_lr_ratio`. Neither update uses weight decay.
    """

    def __init__(self, params, lr, relative_lr_ratio=1.0,
                 betas=(0.9, 0.999), eps=1e-8):
        defaults = dict(lr=lr, relative_lr_ratio=relative_lr_ratio,
                        betas=betas, eps=eps)
        super().__init__(params, defaults)
        for group in self.param_groups:
            if not isinstance(group.get("hyperball"), bool):
                raise ValueError("Each AdamH group must set hyperball to True or False")
            if group["lr"] < 0 or group["relative_lr_ratio"] <= 0 or group["eps"] <= 0:
                raise ValueError("AdamH requires lr >= 0, relative_lr_ratio > 0, eps > 0")
            if not all(0 <= beta < 1 for beta in group["betas"]) or len(group["betas"]) != 2:
                raise ValueError("AdamH requires two betas in [0, 1)")
            if group.get("weight_decay", 0):
                raise ValueError("AdamH does not use weight decay")
            if group["hyperball"]:
                for param in group["params"]:
                    if param.ndim != 2:
                        raise ValueError("Hyperball parameters must be matrices")
                    self.state[param]["initial_norm"] = torch.linalg.vector_norm(param.detach())

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            for param in group["params"]:
                grad = param.grad
                if grad is None:
                    continue
                if grad.is_sparse:
                    raise RuntimeError("AdamH expects dense gradients")
                state = self.state[param]
                if "step" not in state:
                    state.update(step=0, exp_avg=torch.zeros_like(param),
                                 exp_avg_sq=torch.zeros_like(param))
                state["step"] += 1
                step = state["step"]
                mean = state["exp_avg"].lerp_(grad, 1 - beta1)
                variance = state["exp_avg_sq"].mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                denom = variance.sqrt().div_(math.sqrt(1 - beta2 ** step)).add_(group["eps"])
                direction = mean.div(1 - beta1 ** step).div_(denom)

                if group["hyperball"]:
                    radius = state["initial_norm"]
                    norm = torch.linalg.vector_norm(direction)
                    safe_norm = torch.where(norm == 0, 1., norm)
                    relative_lr = group["lr"] * group["relative_lr_ratio"]
                    trial = param - direction * (relative_lr * radius / safe_norm)
                    trial_norm = torch.linalg.vector_norm(trial)
                    # At the origin the projection is undefined. Keep the old weight.
                    safe_trial_norm = torch.where(trial_norm == 0, 1., trial_norm)
                    projected = trial * (radius / safe_trial_norm)
                    param.copy_(torch.where(trial_norm == 0, param, projected))
                else:
                    param.add_(direction, alpha=-group["lr"])
        return loss
