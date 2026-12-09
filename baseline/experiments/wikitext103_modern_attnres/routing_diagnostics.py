"""Summarize routing coefficients from one fixed, held-out forward pass."""
import csv
import math

import torch


class RouteCollector:
    """Keep edge statistics, without retaining activations or per-token tensors."""

    def __init__(self):
        self.rows = []
        self.depth_means = {}

    def record(self, kind, destination, source_labels, weights, source_axis=-1):
        """Read/depth weights select sources; write weights select receiving streams."""
        values = weights.detach().movedim(source_axis, -1).float()
        count = len(source_labels)
        if count == 0 or values.shape[-1] != count or values.numel() == 0:
            raise ValueError(f"Invalid {kind} weights for {destination}: {values.shape}")
        observations = values.numel() // count
        reduce_dims = tuple(range(values.ndim - 1))
        if reduce_dims:
            std, mean = torch.std_mean(values, dim=reduce_dims, unbiased=False)
        else:
            mean, std = values, torch.zeros_like(values)
        means, stds = torch.stack((mean, std)).cpu().tolist()
        if not all(math.isfinite(v) for v in means + stds):
            raise ValueError(f"Non-finite {kind} routing weights for {destination}")
        if kind == "depth":
            self.depth_means[destination] = means
        for label, avg, sd in zip(source_labels, means, stds):
            source, target = (destination, label) if kind == "write" else (label, destination)
            self.rows.append(dict(kind=kind, source=source, destination=target,
                                  n_values=observations, mean=avg, std=sd,
                                  uniform_weight=1 / count if kind in ("depth", "depth_kv", "depth_kv_head") else None))

    def write(self, root, step):
        if not self.rows:
            raise ValueError("The model did not report any routing weights")
        target = root / "routing_records" / f"step-{step:08d}.csv"
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".csv.tmp")
        with tmp.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["step", *self.rows[0]])
            writer.writeheader()
            writer.writerows(dict(step=step, **row) for row in self.rows)
        tmp.replace(target)
