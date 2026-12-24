"""Native fp32 evaluation of Beetle's English 2B and 24B FineWeb controls.

Reference pico_decoder.py at 7e91b9c6a7cc35be3147ceef81226c42eabb8b96
(2B) and 7a74882a1ca95dceb197f3001211859c72745e4f (24B). Read data only.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from torch.nn.attention import SDPBackend, sdpa_kernel


class RMSNorm(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(c.d_model))
        self.eps = c.norm_eps

    def forward(self, x):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps) * self.weight


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        d, m = c.d_model, c.activation_hidden_dim
        self.head_dim = d // c.attention_n_heads
        kv = c.attention_n_kv_heads * self.head_dim
        self.attention_norm = RMSNorm(c)
        self.swiglu_norm = RMSNorm(c)
        self.attention = nn.Module()
        for name, out in (("q_proj", d), ("k_proj", kv), ("v_proj", kv), ("o_proj", d)):
            setattr(self.attention, name, nn.Linear(d, out, bias=False))
        self.swiglu = nn.Module()
        self.swiglu.w_0 = nn.Linear(d, m, bias=False)
        self.swiglu.w_1 = nn.Linear(d, m, bias=False)
        self.swiglu.w_2 = nn.Linear(m, d, bias=False)

    def forward(self, x, phase, mask):
        a, ff = self.attention, self.swiglu
        u = self.attention_norm(x)

        def heads(proj, rotate):
            h = proj(u).view(*x.shape[:2], -1, self.head_dim)
            if rotate:
                # RoPE on adjacent channel pairs, one phase per position and pair.
                pairs = torch.view_as_complex(h.unflatten(-1, (-1, 2)))
                h = torch.view_as_real(pairs * phase).flatten(-2)
            return h.transpose(1, 2).contiguous()

        q, k, v = heads(a.q_proj, True), heads(a.k_proj, True), heads(a.v_proj, False)
        att = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)
        x = x + a.o_proj(att.transpose(1, 2).reshape_as(x))
        u = self.swiglu_norm(x)
        return x + ff.w_2(F.silu(ff.w_0(u)) * ff.w_1(u))


class Beetle(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.config = c
        self.embedding_proj = nn.Embedding(c.vocab_size, c.d_model)
        self.layers = nn.ModuleList(Block(c) for _ in range(c.n_layers))
        self.output_norm = RMSNorm(c)
        self.de_embedding_proj = nn.Linear(c.d_model, c.vocab_size, bias=False)

    def forward(self, input_ids, use_cache=False):
        c, n = self.config, input_ids.size(1)
        if use_cache or n > c.max_seq_len:
            raise ValueError("Expected an uncached Beetle context within max_seq_len")
        x = self.embedding_proj(input_ids)
        d = c.d_model // c.attention_n_heads
        idx = torch.arange(0, d, 2, device=x.device, dtype=torch.float32)
        theta = torch.outer(torch.arange(n, device=x.device), 1. / c.position_emb_theta ** (idx/d))
        phase = torch.polar(torch.ones_like(theta), theta)[None, :, None, :]
        mask = x.new_full((n, n), -torch.inf).triu_(diagonal=1)
        with sdpa_kernel(SDPBackend.MATH):
            for block in self.layers:
                x = block(x, phase, mask)
        return SimpleNamespace(logits=self.de_embedding_proj(self.output_norm(x)).float())


def projections(model):
    for i, layer in enumerate(model.layers):
        for role in ("K", "Q", "V", "O"):
            # Count the one physical K/V head once, before broadcast to the queries.
            yield i, role, getattr(layer.attention, role.lower() + "_proj").weight.detach()
        for name, proj in (("gate", layer.swiglu.w_0), ("up", layer.swiglu.w_1),
                           ("down", layer.swiglu.w_2)):
            yield i, name, proj.weight.detach()


def load(folder, tok=None):
    folder = Path(folder)
    raw = json.loads((folder / "config.json").read_text())
    expected = dict(model_type="pico_decoder", n_layers=14, d_model=768, vocab_size=50000,
                    attention_n_heads=12, attention_n_kv_heads=1, activation_hidden_dim=3072,
                    max_seq_len=512, position_emb_theta=10000., norm_eps=1e-5)
    for key, value in expected.items():
        if raw[key] != value:
            raise ValueError(f"Unsupported Beetle configuration {key}={raw[key]!r}")
    if tok is None:
        from transformers import PreTrainedTokenizerFast
        tok = PreTrainedTokenizerFast(tokenizer_file=str(folder / "tokenizer.json"))
    if tok.convert_tokens_to_ids("<s>") != 1:
        raise ValueError("Unexpected Beetle tokenizer")
    model = Beetle(SimpleNamespace(**raw)).float()
    model.load_state_dict(load_file(str(folder / "model.safetensors")), strict=True)
    return model.eval(), tok
