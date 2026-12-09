"""Parameter-free, same-token depth attention at KV-head resolution.

Reference: Zeng et al., Depth-Attention: Cross-Layer Value Mixing for
Language Models (2026). Use stride 1 for this six-block model.
"""
import torch


def mix_values(q, k, v, history):
    # q [B,H,T,D]; k,v [B,G,T,D]; prior entries contain (k, mixed_v).
    b, h, t, d = q.shape
    g = k.shape[1]
    if not history:
        # Preserve the exact baseline first layer; one source has weight one.
        return v, torch.ones_like(v[..., :1], dtype=torch.float32)
    qg = q.reshape(b, g, h // g, t, d).float().mean(dim=2)
    keys = torch.stack([old_k for old_k, _ in history] + [k], dim=-2)
    values = torch.stack([old_v for _, old_v in history] + [v], dim=-2)
    scores = (qg.unsqueeze(-2) * keys.float()).sum(dim=-1) * (d ** -0.5)
    weights = scores.softmax(dim=-1)
    mixed = (weights.to(v.dtype).unsqueeze(-1) * values).sum(dim=-2)
    return mixed, weights
