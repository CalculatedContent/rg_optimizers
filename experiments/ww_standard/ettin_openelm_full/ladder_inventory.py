"""Inventory the learned matrices used by the data-only ladder adapters."""
import json
import re


def _weights(model):
    """Use registered weights or the adapter's explicit validated state, never caches."""
    kind = getattr(model.config, "model_type", None)
    if hasattr(model, "raw") and kind == "gpt_neox":
        # The strict loader copied these into HF for inference. Its projections
        # still refer to the original tensors. Do not count the HF copy again.
        from neox_data import hf_state
        raw = hf_state(model.raw, model.config.num_hidden_layers)
        if {k: t.shape for k, t in raw.items() if t.ndim == 2} != {
                k: t.shape for k, t in model.named_parameters(remove_duplicate=False) if t.ndim == 2}:
            raise ValueError("Native NeoX and loaded matrix inventories differ")
        yield from raw.items()
        return
    yield from model.named_parameters(remove_duplicate=False)
    if kind == "neelnanda_gelu":
        # This adapter stores frozen weights as buffers, including the unembedding.
        yield from model.named_buffers(remove_duplicate=False)
    elif kind in ("akio", "lab_tiny_ptbr"):
        yield "embed", model.embed
        yield "lm_head.weight", model.embed
        for block, layer in enumerate(model.layers):
            for name, tensor in layer.items():
                yield f"layers.{block}.{name}", tensor
    elif kind == "openelm":
        yield "lm_head.weight", model.token_embeddings.weight
    elif kind in ("opensci", "anvaya"):
        # Both forward methods use the embedding directly in the final linear map.
        yield "lm_head.weight", (model.tok_emb if kind == "anvaya" else model.model.embed_tokens).weight
    elif isinstance(getattr(model, "w", None), dict):
        # Dynamic ALiBi and nanoGPT keep a plain dictionary of frozen weights.
        for name, tensor in model.w.items():
            if kind == "heineman_nanogpt" and name == "lm_head.weight":
                # ngpt.Decoder verifies the tied pair before converting to fp32.
                tensor = model.w["wte.weight"]
            yield name, tensor


def _view(t):
    """Match a whole matrix or its transpose, never a slice or equal-valued copy."""
    if t.ndim != 2 or not t.is_floating_point() or t.is_meta or not t.numel():
        raise ValueError("Expected a materialized floating-point matrix")
    return t.device, t.dtype, t.data_ptr(), tuple(sorted(zip(t.shape, t.stride())))


def _key(name, packed_gate):
    block = re.search(r"(?:^|\.)(?:layers|blocks|h)\.(\d+)\.", name)
    i = int(block[1]) if block else -1
    leaf = name.removesuffix(".weight").rsplit(".", 1)[-1]
    if leaf in ("wte", "embed_tokens", "embed_in", "word_embeddings", "embedding",
                "embeddings", "embedding_proj", "tok_emb", "embed", "token_embedding", "token_embeddings", "tok_embeddings"):
        return -1, "token_embedding"
    if leaf in ("wpe", "position_embeddings", "position", "position_embedding"):
        return -1, "position_embedding"
    if leaf in ("lm_head", "embed_out", "de_embedding_proj", "unembed", "output", "decoder"):
        return -1, "lm_head"
    if leaf in ("c_attn", "query_key_value", "qkv", "qkv_proj"):
        return i, "packed_qkv"
    if leaf in ("gate_up_proj", "Wi", "proj_1") or (leaf == "gate_proj" and packed_gate):
        return i, "packed_gate_up"
    return i, "other:" + name


def matrix_inventory(model, projections):
    """Return (block, role, tensor, metadata) records. Count only native rows for
    unique-weight aggregates. Derived rows preserve the logical projection series.
    """
    native = {}
    vocab = set()
    packed_gate = isinstance(getattr(model, "w", None), dict)
    for name, t in _weights(model):
        if t.ndim != 2:
            continue
        key = _key(name, packed_gate)
        vocab.add(key[1])
        _, aliases = native.setdefault(_view(t), (t.detach(), {}))
        aliases[name] = key
    if not {"token_embedding", "lm_head"} <= vocab:
        raise ValueError("Missing input embedding or vocabulary head in weight inventory")

    extras = {}
    for view, (tensor, aliases) in native.items():
        keys = list(aliases.values())
        key = (-1, "token_embedding") if (-1, "token_embedding") in keys else keys[0]
        if key in extras:
            raise ValueError(f"Ambiguous native matrix role {key}")
        extras[key] = view

    result = []
    used = set()

    def emit(key, t, scope, names):
        if key in used:
            raise ValueError(f"Duplicate matrix role {key}")
        used.add(key)
        result.append((*key, t.detach(), dict(ww_scope=scope, ww_names=json.dumps(sorted(names)))))

    for block, role, t in projections(model):
        view = _view(t)
        if view in native:
            _, aliases = native.pop(view)
            emit((block, role), t, "native", aliases)
        else:
            packed = {"Q": "packed_qkv", "K": "packed_qkv", "V": "packed_qkv",
                      "up": "packed_gate_up", "gate": "packed_gate_up"}.get(role)
            parent = extras.get((block, packed))
            if parent not in native:
                raise ValueError(f"Unmatched projection {block}/{role}")
            emit((block, role), t, "derived", native[parent][1])
    for key, view in extras.items():
        if view in native:
            tensor, aliases = native[view]
            emit(key, tensor, "native", aliases)
    return result


def check_inventory(checkpoint, data):
    """Reconcile both estimator rows with the inventory recorded before fitting."""
    from collections import Counter
    expected = checkpoint["matrix_inventory"]
    keys = [(m["block"], m["role"]) for m in expected]
    if not keys or len(set(keys)) != len(keys) or (-1, "token_embedding") not in keys:
        raise ValueError("Invalid native weight inventory")
    desired = Counter((m["block"], m["role"], m["scope"], m["names"], e)
                      for m in expected for e in ("MLE", "Slope-MP"))
    actual = Counter(zip(*(data[k] for k in ("ww_block", "ww_role", "ww_scope", "ww_names",
                                              "ww_estimator")), strict=True))
    if desired != actual:
        raise ValueError("Missing, duplicate or unexpected matrix/estimator output")
    return sum(m["scope"] == "native" for m in expected)
