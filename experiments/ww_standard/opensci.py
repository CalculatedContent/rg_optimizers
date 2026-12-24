"""CPU inference adapter for Open-Sci-Ref v0.01 0.13B C4, without remote code.

Reference: open-sci/open-sci-ref-v0.01-0.13b-c4-300B-4096-warmup25000-lr0.006-2
modeling_opensci.py at 565aec00ace141f60fb72245a8de548cfba894e9.
Only complete, unpadded causal sequences in eval mode are needed for this study.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file


def _rms(x, norm):
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + norm.eps) * norm.weight


def _rope(x, cos, sin):
    left, right = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-right, left), dim=-1) * sin


class _Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        h, f, d = cfg.hidden_size, cfg.intermediate_size, cfg.head_dim
        self.input_layernorm = nn.RMSNorm(h, eps=cfg.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(h, eps=cfg.rms_norm_eps)
        self.self_attn = a = nn.Module()
        for proj in ('k_proj', 'q_proj', 'v_proj', 'o_proj'):
            setattr(a, proj, nn.Linear(h, h, bias=cfg.attention_bias))
        a.q_layernorm = nn.RMSNorm(d, eps=cfg.rms_norm_eps)
        a.k_layernorm = nn.RMSNorm(d, eps=cfg.rms_norm_eps)
        self.mlp = m = nn.Module()
        m.gate_proj = nn.Linear(h, f, bias=cfg.mlp_bias)
        m.up_proj = nn.Linear(h, f, bias=cfg.mlp_bias)
        m.down_proj = nn.Linear(f, h, bias=cfg.mlp_bias)

    def forward(self, x, cos, sin):
        a, m = self.self_attn, self.mlp
        z = _rms(x, self.input_layernorm)
        shape = (*z.shape[:2], -1, cos.shape[-1])
        q, k, v = (p(z).view(shape).transpose(1, 2) for p in (a.q_proj, a.k_proj, a.v_proj))
        # The source normalizes each query and key head before split-half RoPE.
        q = _rope(_rms(q, a.q_layernorm), cos, sin)
        k = _rope(_rms(k, a.k_layernorm), cos, sin)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + a.o_proj(attn.transpose(1, 2).reshape_as(x))
        z = _rms(x, self.post_attention_layernorm)
        return x + m.down_proj(F.silu(m.gate_proj(z)) * m.up_proj(z))


class _OpenSci(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.config = cfg
        self.model = root = nn.Module()
        root.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        root.layers = nn.ModuleList(_Block(cfg) for _ in range(cfg.num_hidden_layers))
        root.norm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)

    def forward(self, input_ids, use_cache=False):
        if use_cache or input_ids.ndim != 2 or not 0 < input_ids.shape[1] <= self.config.max_position_embeddings:
            raise ValueError("Open-Sci expects complete unpadded sequences in range and use_cache=False")
        x = self.model.embed_tokens(input_ids)
        d = self.config.head_dim
        freqs = torch.arange(0, d, 2, dtype=torch.float32, device=x.device)
        inv = 1.0 / (self.config.rope_theta ** (freqs / d))
        pos = torch.arange(x.shape[1], dtype=torch.float32, device=x.device)
        phase = torch.outer(pos, inv).repeat(1, 2)
        cos, sin = phase.cos(), phase.sin()
        for block in self.model.layers:
            x = block(x, cos, sin)
        logits = F.linear(_rms(x, self.model.norm), self.model.embed_tokens.weight)
        return SimpleNamespace(logits=logits)


def load(folder):
    folder = Path(folder)
    cfg = json.loads((folder / 'config.json').read_text())
    expected = dict(model_type='opensci', hidden_size=512, head_dim=64, num_attention_heads=8,
                    num_key_value_heads=8, num_hidden_layers=22, intermediate_size=2256,
                    vocab_size=50304, max_position_embeddings=4096, mlp_bias=True, attention_bias=True,
                    qk_layernorm=True, hidden_act='silu', rms_norm_eps=1e-5, rope_theta=10000,
                    rope_scaling=None, tie_word_embeddings=True)
    mismatch = {k: cfg.get(k) for k, v in expected.items() if cfg.get(k) != v}
    if mismatch:
        raise ValueError(f'Unexpected Open-Sci v0.01 0.13B config fields {mismatch}')
    with torch.device('meta'):
        model = _OpenSci(SimpleNamespace(**cfg))
    state = load_file(str(folder / 'model.safetensors'), device='cpu')
    if 'lm_head.weight' in state and not torch.equal(state.pop('lm_head.weight'), state['model.embed_tokens.weight']):
        raise ValueError('Open-Sci output embedding differs from the declared tied embedding')
    if any(not x.is_floating_point() for x in state.values()):
        raise ValueError('Expected unquantized floating-point model weights')
    model.load_state_dict(state, strict=True, assign=True)
    return model.float().eval().requires_grad_(False)


def projections(model):
    for i, layer in enumerate(model.model.layers):
        a, m = layer.self_attn, layer.mlp
        for r, p in (('K', a.k_proj), ('Q', a.q_proj), ('V', a.v_proj), ('O', a.o_proj),
                     ('up', m.up_proj), ('gate', m.gate_proj), ('down', m.down_proj)):
            yield i, r, p.weight.detach()
