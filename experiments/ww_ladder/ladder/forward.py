"""FP32, causal CPU probe evaluation for the published Pythia and DataDecide families.

The caller supplies fixed, unpadded windows of native token IDs. Every target
after the first token in each window is scored once. No hub code is executed.
The softmax covers the full stored LM head (including the OLMo padded rows).
"""
import math

import torch
import torch.nn.functional as F


def _angles(length, dim, theta):
    if not dim or dim % 2:
        raise ValueError(f"invalid rotary width {dim}")
    inv = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    phase = torch.outer(torch.arange(length, dtype=torch.float32), inv).repeat(1, 2)
    return phase.cos(), phase.sin()


def _rope(x, cos, sin):
    d = cos.shape[-1]
    a, b = x[..., :d].chunk(2, dim=-1)
    rotated = x[..., :d] * cos + torch.cat((-b, a), dim=-1) * sin
    return torch.cat((rotated, x[..., d:]), dim=-1) if d != x.shape[-1] else rotated


def _attention(q, k, v, angles):
    # [time, heads, head_dim] -> [batch=1, heads, time, head_dim]
    q, k, v = (t.transpose(0, 1).unsqueeze(0) for t in (q, k, v))
    if q.size(1) != k.size(1):
        if q.size(1) % k.size(1):
            raise ValueError("query head count is not divisible by KV head count")
        k, v = (t.repeat_interleave(q.size(1) // k.size(1), dim=1) for t in (k, v))
    y = F.scaled_dot_product_attention(_rope(q, *angles), _rope(k, *angles), v, is_causal=True)
    return y.squeeze(0).transpose(0, 1).flatten(1)


def _neox(c, weights, ids):
    if c.get("hidden_act", "gelu") != "gelu" or c.get("rope_scaling"):
        raise ValueError("unsupported GPT-NeoX activation or RoPE scaling")
    width, h = c["hidden_size"], c["num_attention_heads"]
    dim, t = width // h, ids.numel()
    rope = _angles(t, int(dim * c.get("rotary_pct", 0.25)), c.get("rotary_emb_base", 10000))

    def norm(x, key):
        return F.layer_norm(x, (width,), weights[key + ".weight"], weights[key + ".bias"],
                            c.get("layer_norm_eps", 1e-5))

    def project(x, key):
        return F.linear(x, weights[key + ".weight"], weights[key + ".bias"])

    x = F.embedding(ids, weights["gpt_neox.embed_in.weight"])
    for i in range(c["num_hidden_layers"]):
        pre = f"gpt_neox.layers.{i}."
        a = project(norm(x, pre + "input_layernorm"), pre + "attention.query_key_value")
        q, k, v = a.reshape(t, h, 3, dim).unbind(dim=2)
        attn = project(_attention(q, k, v, rope), pre + "attention.dense")
        residual = x if c.get("use_parallel_residual", True) else attn + x
        mlp = norm(residual, pre + "post_attention_layernorm")
        mlp = project(F.gelu(project(mlp, pre + "mlp.dense_h_to_4h")), pre + "mlp.dense_4h_to_h")
        x = mlp + attn + x if c.get("use_parallel_residual", True) else mlp + residual
    head = "embed_out.weight" if "embed_out.weight" in weights else "lm_head.weight"
    return norm(x, "gpt_neox.final_layer_norm"), weights[head]


def _olmo(c, weights, ids):
    if (c.get("layer_norm_type") != "rms" or not c.get("rope")
            or c.get("block_type") != "sequential" or c.get("activation_type") != "swiglu"
            or any(c.get(k) for k in ("include_bias", "embedding_layer_norm", "norm_after",
                                      "attention_layer_norm", "alibi", "scale_logits", "weight_tying"))):
        raise ValueError("expected the released DataDecide pre-RMSNorm RoPE architecture")
    width, h = c["d_model"], c["n_heads"]
    dim, t = width // h, ids.numel()
    kv = c.get("n_kv_heads") or (1 if c.get("multi_query_attention") else h)
    rope = _angles(t, dim, c.get("rope_theta", 10000))
    root = "model.transformer." if "model.transformer.wte.weight" in weights else "transformer."

    def norm(x, key):
        scale = torch.rsqrt(x.square().mean(-1, keepdim=True) + c["layer_norm_eps"])
        return (x * scale) * weights[key + ".weight"]

    x = F.embedding(ids, weights[root + "wte.weight"])
    for i in range(c["n_layers"]):
        pre = f"{root}blocks.{i}."
        a = F.linear(norm(x, pre + "attn_norm"), weights[pre + "att_proj.weight"])
        if c.get("clip_qkv") is not None:
            a = a.clamp(-c["clip_qkv"], c["clip_qkv"])
        q, k, v = (p.reshape(t, -1, dim) for p in a.split((width, kv * dim, kv * dim), -1))
        x = x + F.linear(_attention(q, k, v, rope), weights[pre + "attn_out.weight"])
        up, gate = F.linear(norm(x, pre + "ff_norm"), weights[pre + "ff_proj.weight"]).chunk(2, -1)
        x = x + F.linear(F.silu(gate) * up, weights[pre + "ff_out.weight"])
    return norm(x, root + "ln_f"), weights[root + "ff_out.weight"]


@torch.inference_mode()
def perplexities(config, state, probes):
    """Return token-weighted native NLL (nats), perplexity and top-1 counts per probe."""
    forward = {"gpt_neox": _neox, "hf_olmo": _olmo}[config["model_type"]]
    limit = config.get("max_sequence_length") or config["max_position_embeddings"]
    weights = {k: v.float() for k, v in state.items() if k.endswith((".weight", ".bias")) and v.ndim <= 2}
    results = {}
    for name, windows in probes.items():
        rows = torch.as_tensor(windows)
        if (rows.ndim != 2 or rows.dtype != torch.long or len(rows) == 0 or
                not 2 <= rows.shape[1] <= limit + 1 or rows.min() < 0 or rows.max() >= config["vocab_size"]):
            raise ValueError(f"invalid unpadded token windows for {name}")
        count, correct, total = 0, 0, 0.0
        for row in rows:
            hidden, head = forward(config, weights, row[:-1])
            for x, target in zip(hidden.split(128), row[1:].split(128), strict=True):
                logits = F.linear(x, head)
                total += F.cross_entropy(logits, target, reduction="none").double().sum().item()
                correct += (logits.argmax(dim=-1) == target).sum().item()
                count += target.numel()
        mean = total / count
        if not math.isfinite(mean):
            raise ValueError(f"nonfinite cross entropy for {name}")
        results[name] = dict(nll=mean, ppl=math.exp(mean), tokens=count, correct=correct, nll_sum=total)
    return results
