"""Local-only Luciole-1B-Base adapter for Transformers 4.57.3 (native Nemotron)."""
import hashlib
import json
import re


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _state(folder, r):
    from safetensors.torch import load_file

    index = folder / "model.safetensors.index.json"
    single = folder / "model.safetensors"
    if single.is_file() == index.is_file():
        raise ValueError("Expected exactly one local Luciole safetensors layout")
    if single.is_file():
        r["weights_sha256"] = _digest(single)
        return load_file(str(single), device="cpu")
    weights = json.loads(index.read_text())["weight_map"]
    if not isinstance(weights, dict) or not weights:
        raise ValueError("Empty or invalid Luciole shard map")
    r["weights_index_sha256"] = _digest(index)
    names = sorted(set(weights.values()))
    if not all(re.fullmatch(r"model-[0-9]+-of-[0-9]+\.safetensors", n) for n in names):
        raise ValueError("Unexpected Luciole shard filename")
    r["weights_sha256"] = ",".join(_digest(folder / n) for n in names)
    state = {}
    for name in names:
        part = load_file(str(folder / name), device="cpu")
        if set(part) != {k for k, v in weights.items() if v == name}:
            raise ValueError(f"Luciole shard content disagrees with index: {name}")
        state.update(part)
    return state


def projections(model):
    """Expose the six native matrices per block. ReLU-squared has no gate."""
    for i, layer in enumerate(model.model.layers):
        a, f = layer.self_attn, layer.mlp
        for role, module in (("K", a.k_proj), ("Q", a.q_proj), ("V", a.v_proj),
                             ("O", a.o_proj), ("up", f.up_proj), ("down", f.down_proj)):
            yield i, role, module.weight.detach()


def load_model(folder, r):
    """Use only the local JSON files and safetensors. Never import Hub model code."""
    import torch
    from transformers import NemotronConfig, NemotronForCausalLM, PreTrainedTokenizerFast
    from transformers.modeling_utils import no_init_weights

    config, tokenizer = folder / "config.json", folder / "tokenizer.json"
    r.update(architecture="nemotron", config_sha256=_digest(config), tokenizer_sha256=_digest(tokenizer))
    data = json.loads(config.read_text())
    if data.get("model_type") != "nemotron" or data.get("auto_map") or data.get("quantization_config"):
        raise ValueError("Expected the native, unquantized Luciole Nemotron export")
    rope = data.get("rope_parameters") or {}
    if data.get("rope_scaling") or rope.get("rope_type", "default") != "default":
        raise ValueError("Unexpected Luciole RoPE scaling")
    for key in ("rope_theta", "partial_rotary_factor"):
        if key in rope:
            if data.setdefault(key, rope[key]) != rope[key]:
                raise ValueError(f"Conflicting Luciole {key}")
    expected = dict(num_hidden_layers=24, hidden_size=2048, intermediate_size=8192,
                    num_attention_heads=32, num_key_value_heads=8, vocab_size=128000,
                    hidden_act="relu2", partial_rotary_factor=0.5)
    if any(data.get(k) != v for k, v in expected.items()) or data.get("head_dim", 64) != 64:
        raise ValueError("Unexpected Luciole-1B-Base architecture")
    if data.get("rope_theta") not in (10000, 500000, 2000000):
        raise ValueError("Unexpected Luciole rotary base")
    # Only pass explicit architectural inputs to the installed decoder.
    cfg = NemotronConfig(**expected, head_dim=64, rope_theta=data["rope_theta"],
                         max_position_embeddings=data["max_position_embeddings"],
                         norm_eps=data.get("norm_eps", 1e-5), use_cache=False,
                         tie_word_embeddings=data.get("tie_word_embeddings", False),
                         attention_bias=data.get("attention_bias", False),
                         mlp_bias=data.get("mlp_bias", False), attn_implementation="sdpa")
    r.update(rope_theta=cfg.rope_theta, partial_rotary_factor=cfg.partial_rotary_factor,
             tie_word_embeddings=cfg.tie_word_embeddings)
    tok = PreTrainedTokenizerFast(tokenizer_file=str(tokenizer))
    if max(tok.get_vocab().values()) >= cfg.vocab_size:
        raise ValueError("Luciole tokenizer exceeds the model vocabulary")
    state = _state(folder, r)
    embedding, head = "model.embed_tokens.weight", "lm_head.weight"
    if cfg.tie_word_embeddings:
        if embedding in state and head in state and not torch.equal(state[embedding], state[head]):
            raise ValueError("Luciole tied vocabulary weights disagree")
        if embedding not in state:
            state[embedding] = state[head]
        state[head] = state[embedding]
    if any(not t.is_floating_point() for t in state.values()):
        raise ValueError("Unexpected non-floating Luciole parameter")
    r["bf16_source"] = all(t.dtype == torch.bfloat16 for t in state.values())
    # Keep CPU fp32 scoring consistent with the other small models. Only skip
    # random initialization; strict loading requires every parameter.
    with no_init_weights():
        model = NemotronForCausalLM(cfg)
    model.tie_weights()
    model.load_state_dict(state, strict=True)
    if (model.lm_head.weight is model.model.embed_tokens.weight) != cfg.tie_word_embeddings:
        raise ValueError("Luciole embedding tie differs from its config")
    r["parameters"] = sum(p.numel() for p in model.parameters())
    return model.eval(), tok, projections
