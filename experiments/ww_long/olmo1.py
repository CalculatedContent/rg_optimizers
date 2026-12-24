"""Read original AI2 hf_olmo tensors into the installed Transformers Olmo decoder."""
import json
from pathlib import Path


def _config(raw):
    from transformers import OlmoConfig

    expected = dict(model_type="hf_olmo", block_type="sequential", block_group_size=1,
                    d_model=2048, n_heads=16, n_layers=16, embedding_size=50304,
                    vocab_size=50280, weight_tying=True, activation_type="swiglu",
                    rope=True, rope_full_precision=True, alibi=False, scale_logits=False,
                    include_bias=False, attention_layer_norm=False, multi_query_attention=False,
                    layer_norm_with_affine=False, layer_norm_type="default")
    diff = {k: raw.get(k) for k, v in expected.items() if raw.get(k) != v}
    if diff:
        raise ValueError(f"Unsupported OLMo-1B configuration {diff}")
    fused = raw.get("mlp_hidden_size") or raw["d_model"] * raw["mlp_ratio"]
    if fused != 16384 or raw.get("n_kv_heads") not in (None, 16) or raw.get("clip_qkv") is not None:
        raise ValueError("Unexpected OLMo-1B projection configuration")
    # Keep all padded logits in the softmax, as in the original tied output head.
    return OlmoConfig(vocab_size=raw["embedding_size"], hidden_size=raw["d_model"],
                      num_hidden_layers=raw["n_layers"], num_attention_heads=raw["n_heads"],
                      num_key_value_heads=raw["n_heads"], intermediate_size=fused // 2,
                      tie_word_embeddings=True, max_position_embeddings=raw["max_sequence_length"],
                      rope_theta=raw.get("rope_theta", 10000.0), pad_token_id=raw["pad_token_id"],
                      eos_token_id=raw["eos_token_id"], attn_implementation="sdpa", use_cache=False)


def _convert(f, cfg):
    """Original attention rows are Q,K,V. SwiGLU uses up * SiLU(gate)."""
    keys = set(f.keys())
    prefix = "model." if "model.transformer.wte.weight" in keys else ""

    def take(name, shape):
        key = prefix + "transformer." + name + ".weight"
        keys.remove(key)
        w = f.get_tensor(key)
        if tuple(w.shape) != shape:
            raise ValueError(f"Wrong shape for {key}: {tuple(w.shape)}, expected {shape}")
        return w.float()

    h, m = cfg.hidden_size, cfg.intermediate_size
    wte = take("wte", (cfg.vocab_size, h))
    state = {"model.embed_tokens.weight": wte, "lm_head.weight": wte}
    for i in range(cfg.num_hidden_layers):
        src, dst = f"blocks.{i}.", f"model.layers.{i}."
        q, k, v = take(src + "att_proj", (3*h, h)).chunk(3, dim=0)
        o = take(src + "attn_out", (h, h))
        up, gate = take(src + "ff_proj", (2*m, h)).chunk(2, dim=0)
        down = take(src + "ff_out", (h, m))
        for role, w in zip(("q", "k", "v", "o"), (q, k, v, o), strict=True):
            state[dst + f"self_attn.{role}_proj.weight"] = w
        for role, w in zip(("up", "gate", "down"), (up, gate, down), strict=True):
            state[dst + f"mlp.{role}_proj.weight"] = w
    if keys:
        raise ValueError(f"Unmapped OLMo weights {sorted(keys)}")
    return state


def projections(model):
    for i, layer in enumerate(model.model.layers):
        a, f = layer.self_attn, layer.mlp
        for role, proj in (("K", a.k_proj), ("Q", a.q_proj), ("V", a.v_proj), ("O", a.o_proj),
                           ("up", f.up_proj), ("gate", f.gate_proj), ("down", f.down_proj)):
            yield i, role, proj.weight.detach()


def load(row, folder):
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    from transformers import OlmoForCausalLM, PreTrainedTokenizerFast
    from transformers.modeling_utils import no_init_weights

    folder = Path(folder)
    if row["repo"] != "allenai/OLMo-1B" or not (folder / "model.safetensors").is_file():
        raise ValueError("Expected original allenai/OLMo-1B safetensors")
    cfg = _config(json.loads((folder / "config.json").read_text()))
    tokpath = folder / "tokenizer.json"
    if not tokpath.is_file():
        tokpath = Path(hf_hub_download(row["repo"], "tokenizer.json", revision=row["main"]))
    tok = PreTrainedTokenizerFast(tokenizer_file=str(tokpath))
    with no_init_weights():
        model = OlmoForCausalLM(cfg)
    with safe_open(str(folder / "model.safetensors"), framework="pt", device="cpu") as f:
        model.load_state_dict(_convert(f, cfg), strict=True, assign=True)
    model.tie_weights()
    if model.lm_head.weight is not model.model.embed_tokens.weight:
        raise ValueError("OLMo tied embeddings check failed")
    return model.eval(), tok, projections
