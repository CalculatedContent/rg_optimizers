"""Lion+ from Sfyraki and Wang (ICML 2026), Algorithm 8."""

import math

import torch


class LionPlus(torch.optim.Optimizer):
    """Clip the complete gradient, then use it in both Lion momentum updates.

    The defaults come from the paper's nanoGPT Shakespeare experiment (Table 3).
    After step(), last_grad_norm is the total L2 norm before clipping.
    """

    def __init__(self, params, lr=5e-5, betas=(0.95, 0.98), weight_decay=0.01,
                 max_grad_norm=4.0):
        if not math.isfinite(max_grad_norm) or max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be finite and positive")
        defaults = dict(lr=lr, betas=betas, weight_decay=weight_decay,
                        max_grad_norm=max_grad_norm)
        super().__init__(params, defaults)
        for group in self.param_groups:
            if not math.isfinite(group["lr"]) or group["lr"] < 0:
                raise ValueError("lr must be finite and nonnegative")
            if not math.isfinite(group["weight_decay"]) or group["weight_decay"] < 0:
                raise ValueError("weight_decay must be finite and nonnegative")
            if len(group["betas"]) != 2 or not all(0 <= beta < 1 for beta in group["betas"]):
                raise ValueError("betas must be two coefficients in [0, 1)")
            if group["max_grad_norm"] != max_grad_norm:
                raise ValueError("max_grad_norm applies jointly to all parameter groups")
        self.last_grad_norm = None

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        params = (p for group in self.param_groups for p in group["params"])
        self.last_grad_norm = torch.nn.utils.clip_grad_norm_(
            params, self.param_groups[0]["max_grad_norm"], foreach=False
        )
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            lr = group["lr"]
            for param in group["params"]:
                grad = param.grad
                if grad is None:
                    continue
                state = self.state[param]
                if "exp_avg" not in state:
                    state["exp_avg"] = torch.zeros_like(param)
                momentum = state["exp_avg"]
                update = momentum.lerp(grad, 1 - beta1)
                param.mul_(1 - lr * group["weight_decay"])
                param.add_(update.sign_(), alpha=-lr)
                momentum.lerp_(grad, 1 - beta2)
        return loss
