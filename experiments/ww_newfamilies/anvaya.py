"""Full-context fp32 evaluation of the Anvaya-1B FineWeb run.

Architecture reference: Vijayendra/Anvaya-1B, modeling_anvaya.py at
bc9b42060dcf676b0da85bc79fa07c441a7e62c3. No repository code is loaded.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file


class RMSNorm(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(c.hidden_size))
        self.eps = c.rms_norm_eps

    def forward(self, x):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps) * self.weight


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.nheads, self.head_dim = c.num_attention_heads, c.head_dim
        d, m = c.hidden_size, c.intermediate_size
        self.norm1 = RMSNorm(c)
        self.norm2 = RMSNorm(c)
        self.attn = nn.Module()
        self.attn.qkv = nn.Linear(d, 3 * d, bias=False)
        self.attn.out = nn.Linear(d, d, bias=False)
        self.fc = nn.Linear(d, m, bias=False)
        self.proj = nn.Linear(m, d, bias=False)

    def forward(self, x, cos, sin):
        def rotary(p):
            a, b = p.chunk(2, dim=-1)
            return torch.cat((a*cos - b*sin, a*sin + b*cos), dim=-1)

        packed = self.attn.qkv(self.norm1(x))
        q, k, v = packed.view(*x.shape[:2], 3, self.nheads, self.head_dim).transpose(1, 3).unbind(2)
        y = F.scaled_dot_product_attention(rotary(q), rotary(k), v, is_causal=True)
        x = x + self.attn.out(y.transpose(1, 2).reshape_as(x))
        return x + self.proj(F.gelu(self.fc(self.norm2(x)), approximate="tanh"))


class Anvaya(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.config = c
        self.tok_emb = nn.Embedding(c.vocab_size, c.hidden_size)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.num_hidden_layers))
        self.norm = RMSNorm(c)

    def forward(self, input_ids, use_cache=False):
        c, n = self.config, input_ids.size(1)
        if use_cache or n > c.max_position_embeddings:
            raise ValueError("Expected a single uncached context per row")
        x = self.tok_emb(input_ids)
        half = c.head_dim // 2
        idx = torch.arange(half, device=x.device, dtype=torch.float32)
        pos = torch.arange(n, device=x.device, dtype=torch.float32)
        theta = torch.outer(pos, c.rope_theta ** (-idx / half))
        cos, sin = theta.cos(), theta.sin()
        for layer in self.blocks:
            x = layer(x, cos, sin)
        return SimpleNamespace(logits=F.linear(self.norm(x), self.tok_emb.weight))


def projections(model):
    for i, b in enumerate(model.blocks):
        q, k, v = b.attn.qkv.weight.detach().chunk(3, dim=0)
        yield i, "K", k
        yield i, "Q", q
        yield i, "V", v
        yield i, "O", b.attn.out.weight.detach()
        yield i, "up", b.fc.weight.detach()
        yield i, "down", b.proj.weight.detach()


def restore(folder, cfg):
    index = json.loads((folder / "model.safetensors.index.json").read_text())
    weight_map = index["weight_map"]
    names = {"model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"}
    if set(weight_map.values()) != names:
        raise ValueError("Unexpected Anvaya shard layout")
    state = {}
    for name in sorted(names):
        tensors = load_file(str(folder / name))
        if set(tensors) != {k for k, shard in weight_map.items() if shard == name}:
            raise ValueError(f"Keys disagree with the Anvaya index for {name}")
        state.update(tensors)
    with torch.device("meta"):
        model = Anvaya(cfg)
    model.load_state_dict(state, strict=True, assign=True)
    return model.float().eval()


def load(folder, tok=None):
    folder = Path(folder)
    raw = json.loads((folder / "config.json").read_text())
    expected = dict(model_type="anvaya", hidden_size=1536, intermediate_size=6144,
                    num_attention_heads=24, num_hidden_layers=29, head_dim=64,
                    rope_theta=10000., max_position_embeddings=4096, rms_norm_eps=1e-5,
                    activation="gelu_tanh_approx", attention="dense_causal_torch_sdpa",
                    tie_word_embeddings=True, vocab_size=128256)
    for key, value in expected.items():
        if raw[key] != value:
            raise ValueError(f"Unsupported Anvaya configuration {key}={raw[key]!r}")
    if tok is None:
        from transformers import PreTrainedTokenizerFast
        tok = PreTrainedTokenizerFast(tokenizer_file=str(folder / "tokenizer.json"))
    if tok.convert_tokens_to_ids("<|begin_of_text|>") != 128000:
        raise ValueError("Unexpected Anvaya tokenizer")
    return restore(folder, SimpleNamespace(**raw)), tok
