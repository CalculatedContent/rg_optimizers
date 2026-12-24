"""CPU fp32, full-context inference for the plain jkminder/d12_135m_seed4.

Reference: modeling_nanochat_gpt.py at e21351f3375f6ece3f1b240f0b3296d23a574179.
Only the local config, tokenizer JSON and safetensors data are consumed.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file


def norm(x):
    return F.rms_norm(x, (x.size(-1),))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d, m = cfg.hidden_size, cfg.intermediate_size
        self.heads = cfg.num_attention_heads
        self.self_attn = nn.Module()
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            setattr(self.self_attn, name, nn.Linear(d, d, bias=False))
        self.mlp = nn.Module()
        self.mlp.up_proj = nn.Linear(d, m, bias=False)
        self.mlp.down_proj = nn.Linear(m, d, bias=False)

    def forward(self, x, cos, sin):
        batch, length, width = x.shape
        shape = (batch, length, self.heads, width // self.heads)
        u = norm(x)

        def qk(proj):
            # Nanochat rotates the split halves by -theta *before* Q/K RMSNorm.
            a, b = proj(u).reshape(shape).chunk(2, dim=-1)
            h = torch.cat((a*cos + b*sin, b*cos - a*sin), dim=-1)
            return norm(h).transpose(1, 2)

        attn = self.self_attn
        v = attn.v_proj(u).reshape(shape).transpose(1, 2)
        y = F.scaled_dot_product_attention(qk(attn.q_proj), qk(attn.k_proj), v,
                                           is_causal=True)
        x = x + attn.o_proj(y.transpose(1, 2).reshape_as(x))
        return x + self.mlp.down_proj(F.relu(self.mlp.up_proj(norm(x))).square())


class Nanochat(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.config = cfg
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.model.layers = nn.ModuleList(Block(cfg) for _ in range(cfg.num_hidden_layers))
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

    def forward(self, input_ids, use_cache=False):
        c = self.config
        if use_cache or input_ids.size(1) > c.max_position_embeddings:
            raise ValueError("Expected one uncached, in-context sequence per row")
        x = norm(self.model.embed_tokens(input_ids))
        d = c.hidden_size // c.num_attention_heads
        idx = torch.arange(0, d, 2, dtype=torch.float32, device=x.device)
        pos = torch.arange(x.size(1), dtype=torch.float32, device=x.device)
        angles = torch.outer(pos, 1. / c.rope_theta ** (idx / d))[None, :, None, :]
        cos, sin = angles.cos(), angles.sin()
        for layer in self.model.layers:
            x = layer(x, cos, sin)
        logits = self.lm_head(norm(x)).float()
        return SimpleNamespace(logits=c.logit_softcap * torch.tanh(logits / c.logit_softcap))


def projections(model):
    for i, layer in enumerate(model.model.layers):
        for name in ("k", "q", "v", "o"):
            yield i, name.upper(), getattr(layer.self_attn, name + "_proj").weight.detach()
        for name in ("up", "down"):
            yield i, name, getattr(layer.mlp, name + "_proj").weight.detach()


def load(folder, tok=None):
    folder = Path(folder)
    raw = json.loads((folder / "config.json").read_text())
    expected = dict(model_type="nanochat_gpt", hidden_size=768, intermediate_size=3072,
                    num_attention_heads=6, num_key_value_heads=6, num_hidden_layers=12,
                    vocab_size=32768, bos_token_id=32759, max_position_embeddings=2048,
                    logit_softcap=15., rope_theta=100000., window_pattern="L",
                    tie_word_embeddings=False, value_embedding_layers=[], use_smear=False,
                    use_resid_lambdas=False, use_x0_lambdas=False, qk_sharpen_scale=None,
                    backout_layer=None)
    for key, value in expected.items():
        if raw[key] != value:
            raise ValueError(f"Unsupported Nanochat configuration {key}={raw[key]!r}")
    if tok is None:
        from transformers import PreTrainedTokenizerFast
        tok = PreTrainedTokenizerFast(tokenizer_file=str(folder / "tokenizer.json"))
    if tok.convert_tokens_to_ids("<|bos|>") != raw["bos_token_id"]:
        raise ValueError("Unexpected Nanochat tokenizer")
    model = Nanochat(SimpleNamespace(**raw)).float()
    model.load_state_dict(load_file(str(folder / "model.safetensors")), strict=True)
    return model.eval(), tok
