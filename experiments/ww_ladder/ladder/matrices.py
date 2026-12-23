"""Inventory all stored matrices and derived projections without loading model code.

See GPTNeoXAttention in transformers/models/gpt_neox/modeling_gpt_neox.py
and OLMoSequentialBlock, SwiGLU in allenai/OLMo/olmo/model.py.
Axes follow torch.nn.Linear.weight [output, input] throughout.
"""
import re

import torch


def _plan(config, state):
    """Preflight the checkpoint without materializing any weight copies."""
    family = config.get("model_type")
    if family == "gpt_neox":
        width, heads, layers = (int(config[k]) for k in
                                ("hidden_size", "num_attention_heads", "num_hidden_layers"))
        kv_heads = heads
        ff = int(config.get("intermediate_size", 4 * width))
        table = int(config["vocab_size"])
        tied = config.get("tie_word_embeddings", False)
        projection = {
            "attention.query_key_value.weight": "QKV",
            "attention.dense.weight": "O",
            "mlp.dense_h_to_4h.weight": "MLP_UP",
            "mlp.dense_4h_to_h.weight": "MLP_DOWN",
        }
        root = {"embed_in.weight": "EMBED", "embed_out.weight": "HEAD",
                "lm_head.weight": "HEAD"}
        layer_re = re.compile(r"(?:^|\.)layers\.(\d+)\.(.+)$")
        qkv_layout = "head_interleaved_QKV"
    elif family == "hf_olmo":
        if (config.get("block_type", "sequential") != "sequential"
                or config.get("activation_type", "swiglu") != "swiglu"):
            raise ValueError("expected a DataDecide sequential SwiGLU checkpoint")
        width, heads, layers = (int(config[k]) for k in ("d_model", "n_heads", "n_layers"))
        kv_heads = config.get("n_kv_heads")
        if kv_heads is None:
            kv_heads = 1 if config.get("multi_query_attention") else heads
        kv_heads = int(kv_heads)
        size = int(config.get("mlp_hidden_size") or config.get("mlp_ratio", 8) * width)
        if size % 2:
            raise ValueError(f"odd SwiGLU projection size {size}")
        ff = size // 2
        table = int(config.get("embedding_size") or config["vocab_size"])
        tied = config.get("weight_tying", False)
        projection = {
            "att_proj.weight": "QKV", "attn_out.weight": "O",
            "ff_proj.weight": "MLP_FUSED", "ff_out.weight": "MLP_DOWN",
        }
        root = {"wte.weight": "EMBED", "ff_out.weight": "HEAD", "lm_head.weight": "HEAD"}
        layer_re = re.compile(r"(?:^|\.)blocks\.(\d+)\.(.+)$")
        qkv_layout = "contiguous_QKV"
    else:
        raise ValueError(f"unknown checkpoint model_type {family!r}")

    if min(heads, width, layers, kv_heads, table, ff) < 1 or width % heads or heads % kv_heads:
        raise ValueError(f"invalid dimensions in {family} config")
    kv_width = width // heads * kv_heads
    shapes = {"EMBED": (table, width), "HEAD": (table, width),
              "QKV": (width + 2 * kv_width, width), "O": (width, width),
              "MLP_UP": (ff, width), "MLP_DOWN": (width, ff),
              "MLP_FUSED": (2 * ff, width)}
    required = {(i, role) for i in range(layers) for role in projection.values()}
    required.add((None, "EMBED"))
    if not tied:
        required.add((None, "HEAD"))
    seen, items = set(), []
    for key, tensor in state.items():
        if tensor.ndim != 2:
            continue
        m = layer_re.search(key)
        if m:
            block, suffix = int(m[1]), m[2]
            if block >= layers:
                raise ValueError(f"{key} exceeds configured layer count {layers}")
            role = projection.get(suffix, "OTHER")
        else:
            block = None
            suffix = ".".join(key.split(".")[-2:])
            role = root.get(suffix, "OTHER")
        if role in shapes:
            if tuple(tensor.shape) != shapes[role]:
                raise ValueError(f"{key}: shape {tuple(tensor.shape)}, expected {shapes[role]}")
            if (block, role) in seen:
                raise ValueError(f"duplicate {role} in block {block}: {key}")
            seen.add((block, role))
        layout = {"QKV": qkv_layout, "MLP_FUSED": "contiguous_up_gate"}.get(role, "stored")
        items.append((key, block, role, layout))
    missing = required - seen
    if missing:
        raise ValueError(f"missing required matrices: {sorted(missing, key=str)}")
    items.sort(key=lambda x: (layers if x[1] is None else x[1], x[0]))
    return items, heads, width, kv_width


def _arrays(weights, role, layout, heads, width, kv_width):
    yield role, weights
    if role == "QKV":
        if layout == "head_interleaved_QKV":
            # GPT-NeoX stores Q0 K0 V0 Q1 K1 V1 ... in output-row order.
            packed = weights.reshape(heads, 3, width // heads, width)
            for i, name in enumerate(("Q", "K", "V")):
                yield name, packed[:, i].reshape(width, width)
        else:
            # The OLMo block splits Q, K, V before separating attention heads.
            yield from zip(("Q", "K", "V"), weights.split((width, kv_width, kv_width), dim=0))
    elif role == "MLP_FUSED":
        # OLMo computes silu(gate) * up after splitting the output in two.
        yield from zip(("MLP_UP", "MLP_GATE"), weights.chunk(2, dim=0))


def iter_matrices(config, state):
    """Yield (name, independent float32 array, metadata) for each raw and derived matrix.

    block is a zero-based index or None for top-level matrices. The derived views
    are not extra model parameters. Always use kind='raw' for parameter totals.
    """
    items, heads, width, kv_width = _plan(config, state)
    for parent, block, source_role, layout in items:
        weight = state[parent].detach()
        for role, view in _arrays(weight, source_role, layout, heads, width, kv_width):
            derived = role != source_role
            name = f"{parent}::{role}" if derived else parent
            # Isolate each analysis so in-place shuffles cannot modify later splits.
            array = view.to(device="cpu", dtype=torch.float32, copy=True,
                            memory_format=torch.contiguous_format).numpy()
            yield name, array, {"block": block, "role": role,
                                "kind": "derived" if derived else "raw",
                                "parent": parent, "layout": layout}
