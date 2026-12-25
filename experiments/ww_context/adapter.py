"""SmolLM2 base decoder, using only local data and the native Llama implementation."""
import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast


def _load_state(path, model):
    safe = path / "model.safetensors"
    if safe.is_file():
        state = load_file(str(safe), device="cpu")
    else:
        state = torch.load(path / "pytorch_model.bin", map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not all(
        isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in state.items()
    ):
        raise ValueError("Expected a data-only tensor state dict")
    if model.config.tie_word_embeddings:
        a, b = "model.embed_tokens.weight", "lm_head.weight"
        if a in state and b in state and not torch.equal(state[a], state[b]):
            raise ValueError("Input and output tensors disagree for tied embeddings")
        if a in state or b in state:
            state[a] = state[b] = state[a] if a in state else state[b]
    model.load_state_dict(state, strict=True)
    if model.config.tie_word_embeddings and model.model.embed_tokens.weight is not model.lm_head.weight:
        raise ValueError("Model is missing the configured embedding tie")


def _projections(model):
    c = model.config
    d, h, kv, m = c.hidden_size, c.num_attention_heads, c.num_key_value_heads, c.intermediate_size
    layers = model.model.layers
    if len(layers) != c.num_hidden_layers or min(len(layers), d, h, kv, m) <= 0 or d % h or h % kv:
        raise ValueError("Invalid SmolLM2 model geometry")
    head = c.head_dim or d // h
    # GQA shares K and V heads. Measure each stored matrix directly, without replication.
    shapes = {"Q": (h * head, d), "K": (kv * head, d), "V": (kv * head, d),
              "O": (d, h * head), "up": (m, d), "gate": (m, d), "down": (d, m)}
    result = []
    for i, layer in enumerate(layers):
        a, f = layer.self_attn, layer.mlp
        roles = {"Q": a.q_proj.weight, "K": a.k_proj.weight, "V": a.v_proj.weight,
                 "O": a.o_proj.weight, "up": f.up_proj.weight,
                 "gate": f.gate_proj.weight, "down": f.down_proj.weight}
        stored = {id(p) for p in layer.parameters() if p.ndim == 2}
        if len(stored) != len(shapes) or stored != {id(w) for w in roles.values()}:
            raise ValueError(f"Block {i} projection coverage mismatch")
        for role, w in roles.items():
            if tuple(w.shape) != shapes[role]:
                raise ValueError(f"Unexpected shape for {i}/{role}: {tuple(w.shape)}")
            result.append((i, role, w.detach().contiguous()))
    return result


def load_model(path, family):
    """Return the CPU causal LM, fast tokenizer and seven projections per block."""
    if family != "smollm2":
        raise ValueError(f"Unexpected family: {family}")
    path = Path(path)
    cfg = json.loads((path / "config.json").read_text())
    if cfg.get("model_type") != "llama" or cfg.get("auto_map") or cfg.get("quantization_config"):
        raise ValueError("Expected a native, nonquantized Llama checkpoint")
    config = LlamaConfig.from_dict(cfg)
    config._attn_implementation = "eager"
    config.use_cache = False
    config.return_dict = True
    model = LlamaForCausalLM(config).cpu().float()
    _load_state(path, model)
    model.eval().requires_grad_(False)
    # Both scorers encode with add_special_tokens=False. No BOS is prepended.
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(path / "tokenizer.json"))
    return model, tokenizer, _projections(model)
