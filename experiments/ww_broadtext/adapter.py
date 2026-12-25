"""Pinned local Transformers 4.57.3 adapters. No Hub code or automatic model selection."""
import json
import re
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import PreTrainedTokenizerFast


def _load_state(path, model, family):
    # No fallback to unrestricted pickle for legacy .bin checkpoints.
    safe = path / "model.safetensors"
    if safe.is_file():
        state = load_file(str(safe), device="cpu")
    else:
        state = torch.load(path / "pytorch_model.bin", map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not all(
        isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in state.items()
    ):
        raise ValueError("Expected a data-only tensor state dict")
    if family == "pythia":
        # Earlier NeoX exports persist deterministic masks and rotary buffers.
        for k in list(state):
            if re.fullmatch(r"gpt_neox\.layers\.\d+\.attention\.(bias|masked_bias|rotary_emb\.inv_freq)", k):
                del state[k]
    if model.config.tie_word_embeddings:
        a, b = (("model.embeddings.tok_embeddings.weight", "decoder.weight") if family == "ettin"
                else ("gpt_neox.embed_in.weight", "embed_out.weight"))
        if a in state and b in state and not torch.equal(state[a], state[b]):
            raise ValueError("Input and output tensors disagree for tied embeddings")
        if a in state or b in state:
            state[a] = state[b] = state[a] if a in state else state[b]
    model.load_state_dict(state, strict=True)


def _projections(model, family):
    c = model.config
    d, h, m = c.hidden_size, c.num_attention_heads, c.intermediate_size
    layers = model.model.layers if family == "ettin" else model.gpt_neox.layers
    if len(layers) != c.num_hidden_layers or d % h:
        raise ValueError("Invalid model geometry")
    result = []
    for i, layer in enumerate(layers):
        if family == "ettin":
            # Transformers ModernBertDecoderMLP.forward computes act(input) * gate.
            a = layer.attn
            up, gate = layer.mlp.Wi.weight.chunk(2, dim=0)
            roles = {"Q": a.q_proj.weight, "K": a.k_proj.weight, "V": a.v_proj.weight,
                     "O": a.Wo.weight, "up": up, "gate": gate, "down": layer.mlp.Wo.weight}
        else:
            # GPTNeoXAttention.forward views [batch, seq, heads, 3*head_dim].
            a = layer.attention
            packed = a.query_key_value.weight.view(h, 3, d // h, d)
            q, k, v = (w.reshape(d, d) for w in packed.unbind(dim=1))
            roles = {"Q": q, "K": k, "V": v, "O": a.dense.weight,
                     "up": layer.mlp.dense_h_to_4h.weight, "down": layer.mlp.dense_4h_to_h.weight}
        if sum(p.numel() for p in layer.parameters() if p.ndim == 2) != sum(w.numel() for w in roles.values()):
            raise ValueError(f"Block {i} projection coverage mismatch")
        for role, w in roles.items():
            shape = (m, d) if role in ("up", "gate") else (d, m) if role == "down" else (d, d)
            if w.shape != shape:
                raise ValueError(f"Unexpected shape for {i}/{role}: {tuple(w.shape)}")
            result.append((i, role, w.detach().contiguous()))
    return result


def load_model(path, family):
    """Returns a native CPU causal LM, fast tokenizer, and list of block projections."""
    path = Path(path)
    if family == "ettin":
        from transformers.models.modernbert_decoder import (
            ModernBertDecoderConfig as Config, ModernBertDecoderForCausalLM as Model,
        )
    elif family == "pythia":
        from transformers.models.gpt_neox import GPTNeoXConfig as Config, GPTNeoXForCausalLM as Model
    else:
        raise ValueError(f"Unexpected family: {family}")
    cfg = json.loads((path / "config.json").read_text())
    if cfg.get("model_type") != Config.model_type or cfg.get("auto_map") or cfg.get("quantization_config"):
        raise ValueError("Expected a native, nonquantized checkpoint")
    config = Config.from_dict(cfg)
    config._attn_implementation = "eager"
    config.use_cache = False
    config.return_dict = True
    model = Model(config).cpu().float()
    _load_state(path, model, family)
    model.eval().requires_grad_(False)
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(path / "tokenizer.json"))
    return model, tokenizer, _projections(model, family)
