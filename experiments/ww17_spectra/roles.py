"""Classify original 2-D checkpoint tensors and unpack attention by storage layout.

Input is the raw [output, input] weight. All projected rows are preserved in
their original order within a role. No per-head or transposed duplicates.
"""

from decoder import HYBRID, hybrid_roles

# (hidden_size, num_attention_heads) in each EleutherAI checkpoint config.json.
_PYTHIA = {
    "eleutherai/pythia-410m": (1024, 16),
    "eleutherai/pythia-1.4b": (2048, 16),
    "eleutherai/pythia-6.9b": (4096, 32),
    "eleutherai/pythia-12b": (5120, 40),
}

_ATTN = {
    "query": "Q", "q_proj": "Q", "to_q": "Q",
    "key": "K", "k_proj": "K", "to_k": "K",
    "value": "V", "v_proj": "V", "to_v": "V",
    "o_proj": "O", "out_proj": "O", "to_out": "O",
    # The latent attention factors in Moonlight are not standalone keys.
    "kv_a_proj_with_mqa": "KV_A", "kv_b_proj": "KV_B",
}


def _role(module):
    parts = module.split(".")
    leaf = parts[-1]
    if leaf in _ATTN:
        return _ATTN[leaf]
    if module.endswith((".attention.dense", ".attention.output.dense",
                        ".attention.proj", ".attn.proj", ".to_out.0")):
        return "O"
    if leaf in {"lm_head", "embed_out"}:
        return "lm_head"
    if leaf in {"embed_tokens", "embed_in", "wte", "wpe", "position_embeddings",
                "word_embeddings", "embedding_table", "pos_embed"}:
        return "embedding"
    if "experts" in parts or "shared_experts" in parts:
        return "expert"
    if module.endswith((".mlp.gate", ".block_sparse_moe.gate")):
        return "router"
    if ("mlp" in parts or "ff" in parts or "feed_forward" in parts
            or module.endswith((".intermediate.dense", ".output.dense"))
            or leaf in {"fc1", "fc2", "gate_proj", "up_proj", "down_proj"}):
        return "MLP"
    return "other"


def projections(model_id, name, tensor):
    """Yield (unique name, role, matrix) for each logical projection."""
    if tensor.ndim != 2:
        raise ValueError(f"Expected a matrix for {name}, got {tensor.shape}")
    if model_id in HYBRID:
        special = hybrid_roles(model_id,name,tensor)
        if special is not None:
            yield from special
            return
    module = name.lower().removesuffix(".weight")
    leaf = module.split(".")[-1]
    if leaf == "query_key_value":
        # GPT-NeoX stores [head, Q/K/V, channels, input], not [Q/K/V, head, ...].
        width, heads = _PYTHIA[model_id.lower()]
        if tuple(tensor.shape) != (3 * width, width):
            raise ValueError(f"Unexpected packed shape {model_id} {name}: {tensor.shape}")
        packed = tensor.reshape(heads, 3, width // heads, width)
        for i, role in enumerate("QKV"):
            yield f"{name}::{role}", role, packed[:, i].reshape(width, width)
    elif leaf == "qkv":
        # Vision Transformer qkv layers concatenate three complete projections.
        if not model_id.lower().startswith("facebook/") or tensor.shape[0] % 3:
            raise ValueError(f"Unknown qkv layout {model_id} {name}: {tensor.shape}")
        packed = tensor.reshape(3, tensor.shape[0] // 3, tensor.shape[1])
        for i, role in enumerate("QKV"):
            yield f"{name}::{role}", role, packed[i]
    else:
        yield name, _role(module), tensor
