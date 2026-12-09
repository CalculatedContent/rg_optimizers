"""Head-specific gated depth attention on the matched Full AttnRes backbone.

Experimental variant, not a published model reproduction. Preserve the shared
GQA keys, give each query head independent depth weights, and interpolate
between its current value and depth-mixed value. Keep recursive value history.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from model import Attention, Decoder, rms

GATE_INIT = 0.05


def head_mix(q, k, current, history, gate):
    """q [B,H,T,D], k [B,G,T,D], current/history V [B,H,T,D].
    gate [B,H,T] in [0,1]. Return mixed V and effective source weights.
    History entries store shared K and previously gated per-query-head V.
    """
    if not history:
        return current, torch.ones_like(current[..., :1], dtype=torch.float32)
    b, h, t, d = q.shape
    groups = k.shape[1]
    grouped_q = q.float().reshape(b, groups, h // groups, t, d)
    # Avoid a [B,H,T,depth,D] materialization.
    keys = [old_k for old_k, _ in history] + [k]
    logits = torch.stack([
        (grouped_q * source.float().unsqueeze(2)).sum(-1).reshape(b, h, t)
        * (d ** -0.5)
        for source in keys
    ], dim=-1)
    weights = logits.softmax(-1) * gate.float().unsqueeze(-1)
    weights = torch.cat((weights[..., :-1],
                         weights[..., -1:] + (1.0 - gate.float()).unsqueeze(-1)), dim=-1)
    base = current.float()
    mixed = base
    for i, (_, old_v) in enumerate(history):
        mixed = mixed + weights[..., i, None] * (old_v.float() - base)
    return mixed.to(current.dtype), weights


class HeadGatedAttention(Attention):
    """Reuse existing initialized projections; no additional RNG draws."""
    def __init__(self, original, depth, gate_init=GATE_INIT):
        nn.Module.__init__(self)
        self.h, self.g, self.hd = original.h, original.g, original.hd
        self.q, self.k, self.v, self.o = original.q, original.k, original.v, original.o
        self.register_buffer("cos", original.cos, persistent=False)
        self.register_buffer("sin", original.sin, persistent=False)
        self.depth = depth
        if depth:
            if not 0 < gate_init < 1:
                raise ValueError("gate_init must be strictly between zero and one")
            self.depth_gate_weight = nn.Parameter(torch.zeros(self.h, self.hd))
            self.depth_gate_bias = nn.Parameter(torch.full(
                (self.h,), math.log(gate_init / (1.0 - gate_init))))
        else:
            # No previous source at block zero, so no unused trainable gate.
            self.register_parameter("depth_gate_weight", None)
            self.register_parameter("depth_gate_bias", None)

    def forward(self, x, depth_history, route_collector=None):
        b, t, d = x.shape
        q = rms(self.q(x).reshape(b, t, self.h, self.hd).transpose(1, 2))
        k = self.rope(rms(self.k(x).reshape(b, t, self.g, self.hd).transpose(1, 2)))
        v = self.v(x).reshape(b, t, self.g, self.hd).transpose(1, 2)
        current = v.repeat_interleave(self.h // self.g, dim=1)
        if depth_history:
            gate_logits = ((q.float() * self.depth_gate_weight.float()[None, :, None, :])
                           .sum(-1) * (self.hd ** -0.5)
                           + self.depth_gate_bias.float()[None, :, None])
            gate = gate_logits.sigmoid()
        else:
            gate = torch.zeros_like(q[..., 0], dtype=torch.float32)
        q = self.rope(q)
        mixed, weights = head_mix(q, k, current, depth_history, gate)
        depth_history.append((k, mixed))
        if route_collector is not None:
            names = [f"block_{i}.attn" for i in range(len(depth_history))]
            dest = f"block_{self.depth}.attn"
            gate_weights = torch.stack((1.0 - gate, gate), dim=-1)
            route_collector.record("depth_kv", dest, names, weights)
            route_collector.record("depth_gate", dest, ["current_path", "depth_path"], gate_weights)
            for head in range(self.h):
                target = f"{dest}.q{head}"
                route_collector.record("depth_kv_head", target, names, weights[:, head])
                route_collector.record("depth_gate_head", target,
                                       ["current_path", "depth_path"], gate_weights[:, head])
        k = k.repeat_interleave(self.h // self.g, dim=1)
        z = F.scaled_dot_product_attention(q, k, mixed, is_causal=True)
        return self.o(z.transpose(1, 2).reshape(b, t, d))


class HeadGatedDepthDecoder(Decoder):
    def __init__(self, config):
        # All backbone tensors have the same initialization as Full AttnRes.
        super().__init__(config)
        init = getattr(config, "head_depth_gate_init", GATE_INIT)
        for i, layer in enumerate(self.layers):
            layer.attention = HeadGatedAttention(layer.attention, i, init)

    def hidden_states(self, input_ids, route_collector=None):
        sources = [self.embed(input_ids)]
        history = []
        for layer in self.layers:
            x = layer.attn_norm(layer.attn_mix(sources, route_collector))
            sources.append(layer.attention(x, history, route_collector))
            sources.append(layer.mlp(layer.mlp_norm(layer.mlp_mix(sources, route_collector))))
        return self.final_norm(self.final_mix(sources, route_collector, "final"))
