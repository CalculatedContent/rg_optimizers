"""Ettin causal decoders. Uses only the installed ModernBertDecoder implementation."""
from pathlib import Path

ROLES = ["Q", "K", "V", "O", "up", "gate", "down"]


def load(row, folder):
    """Use the exact revision's weights and config. Fall back only for tokenizer.json."""
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import ModernBertDecoderForCausalLM, PreTrainedTokenizerFast

    folder = Path(folder)
    if not row["repo"].startswith("jhu-clsp/ettin-decoder-") or "from-encoder" in row["repo"]:
        raise ValueError(f"Expected an Ettin base causal decoder, got {row['repo']}")
    tok_path = folder / "tokenizer.json"
    if not tok_path.is_file():
        tok_path = Path(hf_hub_download(row["repo"], "tokenizer.json", revision=row["main"]))
    # Encode the raw WikiText stream with add_special_tokens=False. The model's
    # tokenizer.json contains the ModernBERT vocabulary, BPE and added tokens.
    tok = PreTrainedTokenizerFast(
        tokenizer_file=str(tok_path), bos_token="[CLS]", eos_token="[SEP]",
        cls_token="[CLS]", sep_token="[SEP]", pad_token="[PAD]", unk_token="[UNK]",
    )
    model, info = ModernBertDecoderForCausalLM.from_pretrained(
        str(folder), local_files_only=True, weights_only=True, dtype=torch.float32,
        attn_implementation="sdpa", output_loading_info=True,
    )
    failures = {k: info[k] for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs") if info.get(k)}
    if failures:
        raise ValueError(f"Ettin state dict did not match native decoder {failures}")
    cfg = model.config
    if cfg.model_type != "modernbert-decoder" or len(model.model.layers) != cfg.num_hidden_layers:
        raise ValueError("Unexpected Ettin architecture")
    for key in ("bos_token_id", "eos_token_id", "pad_token_id"):
        if getattr(tok, key) != getattr(cfg, key):
            raise ValueError(f"Tokenizer/config disagreement for {key}")
    return model.eval(), tok


def projections(model):
    """Yield each attention and feed-forward projection once in every block.

    ModernBertDecoderMLP uses Wi(x).chunk(2, dim=-1) as (input, gate),
    followed by Wo(GELU(input) * gate). Split its weight on the output axis.
    The extra prediction-head dense projection is outside the transformer blocks.
    """
    h, f = model.config.hidden_size, model.config.intermediate_size
    shapes = [(h, h)] * 4 + [(f, h), (f, h), (h, f)]
    for i, layer in enumerate(model.model.layers):
        a, m = layer.attn, layer.mlp
        wi, gate = m.Wi.weight.chunk(2, dim=0)
        weights = (a.q_proj.weight, a.k_proj.weight, a.v_proj.weight,
                   a.Wo.weight, wi, gate, m.Wo.weight)
        for name, w, shape in zip(ROLES, weights, shapes, strict=True):
            if tuple(w.shape) != shape:
                raise ValueError(f"Ettin block {i}, {name}, expected {shape}, got {tuple(w.shape)}")
            yield i, name, w.detach()

