"""Data-only evaluator for David Heineman's 8–64M NanoGPT training-budget grid.

No remote model Python is imported. The authors' model.py uses negative-angle
half-split rotary attention, pre-RMSNorm and GELU. As in training, score the
full 50304-way softmax. Only their sampling code trims to 50257 tokens.
"""
import hashlib
import json
from pathlib import Path
import re
from types import SimpleNamespace

import torch
from torch.nn import functional as F


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def norm(x):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)


class Decoder(torch.nn.Module):
    def __init__(self, cfg, state):
        super().__init__()
        self.config = SimpleNamespace(**cfg, num_hidden_layers=cfg["n_layer"], model_type="heineman_nanogpt")
        self.w = state
        d = cfg["n_embd"]
        vocab = (50304, d)
        shapes = {"wte.weight": vocab, "lm_head.weight": vocab}
        for i in range(cfg["n_layer"]):
            prefix = f"h.{i}."
            shapes.update({prefix + name: shape for name, shape in {
                "attn.c_attn.weight": (3*d, d), "attn.c_proj.weight": (d, d),
                "attn.rotary.inv_freq": (d // cfg["n_head"] // 2,),
                "mlp.c_fc.weight": (4*d, d), "mlp.c_proj.weight": (d, 4*d),
            }.items()})
        if set(state) != set(shapes):
            raise ValueError("Unexpected NanoGPT state keys")
        for key, shape in shapes.items():
            t = state[key]
            if (type(t) is not torch.Tensor or t.layout != torch.strided or t.shape != shape
                    or t.dtype not in (torch.float32, torch.float16, torch.bfloat16)
                    or not torch.isfinite(t).all()):
                raise ValueError("Invalid tensor " + key)
        if not torch.equal(state["wte.weight"], state["lm_head.weight"]):
            raise ValueError("Expected tied token embedding and head")
        self.w = {key: t.detach().float() for key, t in state.items()}

    def block(self, i):
        return {k.removeprefix(f"h.{i}."): v for k, v in self.w.items() if k.startswith(f"h.{i}.")}

    def forward(self, input_ids, use_cache=False):
        batch, length = input_ids.shape
        x = F.embedding(input_ids, self.w["wte.weight"])
        pos = torch.arange(length, dtype=torch.float32)
        for i in range(self.config.n_layer):
            b = self.block(i)
            phase = torch.outer(pos, b["attn.rotary.inv_freq"])
            c, s = phase.cos(), phase.sin()

            def rotate(y):
                a, z = y.chunk(2, dim=-1)
                return torch.cat((a*c + z*s, z*c - a*s), dim=-1)

            packed = F.linear(norm(x), b["attn.c_attn.weight"])
            q, k, v = packed.view(batch, length, 3, self.config.n_head, -1).permute(2, 0, 3, 1, 4)
            y = F.scaled_dot_product_attention(rotate(q), rotate(k), v, is_causal=True)
            y = y.transpose(1, 2).reshape_as(x)
            x = x + (2 * self.config.n_layer) ** -0.5 * F.linear(y, b["attn.c_proj.weight"])
            h = F.gelu(F.linear(norm(x), b["mlp.c_fc.weight"]))
            x = x + F.linear(h, b["mlp.c_proj.weight"])
        return SimpleNamespace(logits=F.linear(norm(x), self.w["lm_head.weight"]))


def projections(model):
    for i in range(model.config.n_layer):
        b = model.block(i)
        for role, tensor in zip("QKV", b["attn.c_attn.weight"].chunk(3, 0)):
            yield i, role, tensor
        yield i, "O", b["attn.c_proj.weight"]
        yield i, "up", b["mlp.c_fc.weight"]
        yield i, "down", b["mlp.c_proj.weight"]


class GPT2:
    def encode(self, text, **kwargs):
        import tiktoken
        return tiktoken.get_encoding("gpt2").encode_ordinary(text)


def load(r, base):
    from huggingface_hub import hf_hub_download
    repo, revision = r["repo"], r["sha"]
    m = re.fullmatch(r"davidheineman/nanogpt-(?:base|(?:chat|code|math|web)-heavy)-(8|16|32|64)m-(?:10|30|100)tpp", repo)
    if not m or not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("Unsupported or unpinned NanoGPT release")
    if int(r["context"]) > 1024 or r.get("bos", "") != "":
        raise ValueError("Use context <= 1024 and no BOS")

    def fetch(name):
        return Path(hf_hub_download(repo_id=repo, filename=name, revision=revision, local_dir=Path(base)/"weights"))
    cfg_path = fetch("config.json")
    cfg = json.loads(cfg_path.read_text())
    depth, width, heads = {"8": (8,128,4), "16": (14,192,6), "32": (13,320,5), "64": (12,512,8)}[m[1]]
    if cfg != dict(n_layer=depth, n_embd=width, n_head=heads, vocab_size=50304):
        raise ValueError("Unrecognized NanoGPT architecture")
    wt = fetch("model.pt")
    r.update(config_sha256=digest(cfg_path), weights_sha256=digest(wt), architecture="heineman_nanogpt")
    checks = json.loads(fetch("provenance.json").read_text())["weights"]
    if [q["sha256"] for q in checks if q["path"] == "model.pt"] != [r["weights_sha256"]]:
        raise ValueError("Author weight hash mismatch")
    checkpoint = torch.load(wt, map_location="cpu", weights_only=True)
    if checkpoint["config"] != cfg:
        raise ValueError("Weights and configuration disagree")
    model = Decoder(cfg, checkpoint["model"])
    r["tok_source"] = "tiktoken==0.12.0:gpt2:encode_ordinary"
    try:
        import tiktoken
        enc = tiktoken.get_encoding("gpt2")
        h = hashlib.sha256()
        for idx in range(50256):
            token = enc.decode_single_token_bytes(idx)
            h.update(len(token).to_bytes(4, "little") + token)
        r["tokenizer_sha256"] = h.hexdigest()
    except Exception as exc:
        r["tokenizer_error"] = str(exc)[:300]
        r["tokenizer_sha256"] = None
    return model.eval(), GPT2(), projections
