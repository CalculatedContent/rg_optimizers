"""Qwen3.5 CPU text inference, one hybrid block at a time. Transformers 5.5.4."""
from pathlib import Path

import json
import numpy as np
import torch
from safetensors import safe_open
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5TextConfig, Qwen3_5DecoderLayer, Qwen3_5RMSNorm, Qwen3_5TextRotaryEmbedding,
)

_VOCAB_CHUNK = 8192
_TOKEN_CHUNK = 2048


def _open(folder):
    index = Path(folder) / "model.safetensors.index.json"
    if index.exists():
        paths = set(json.loads(index.read_text())["weight_map"].values())
        assert len(paths) == 1
        fname, = paths
    else:
        fname = "model.safetensors"
    return safe_open(str(Path(folder) / fname), framework="pt", device="cpu")


def _tied_table(f, config):
    if not config.tie_word_embeddings:
        raise ValueError("Expected a tied Qwen3.5 embedding and head")
    table = f.get_tensor("model.language_model.embed_tokens.weight")
    assert table.shape == (config.vocab_size, config.hidden_size)
    return table


@torch.no_grad()
def make_inputs(folder: Path, dataset: Path):
    """Return config, 64 x 257 token IDs, start offsets and initial hidden states."""
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer

    config = Qwen3_5TextConfig(**json.loads((Path(folder) / "config.json").read_text())["text_config"])
    config._attn_implementation = "sdpa"
    config.use_cache = False
    assert set(config.layer_types) <= {"linear_attention", "full_attention"}
    tokenizer = Tokenizer.from_file(str(Path(folder) / "tokenizer.json"))
    text = "\n\n".join(pq.read_table(dataset, columns=["text"]).column("text").to_pylist())
    tokens = torch.tensor(tokenizer.encode(text, add_special_tokens=False).ids, dtype=torch.long)
    starts = np.linspace(0, (len(tokens) - 1) // 256 - 1, 64, dtype=np.int64) * 256
    assert np.all(np.diff(starts) >= 256)
    ids = tokens[torch.from_numpy(starts)[:, None] + torch.arange(257)]
    with _open(folder) as f:
        table = _tied_table(f, config)
        initial = torch.nn.functional.embedding(ids[:, :-1], table).float()
    return config, ids, starts, initial


@torch.no_grad()
def load_layer(folder: Path, config, index: int):
    """Materialize only this decoder layer, including all gates, norms and recurrent parameters."""
    assert 0 <= index < config.num_hidden_layers
    with torch.device("meta"):
        layer = Qwen3_5DecoderLayer(config, index)
    prefix = f"model.language_model.layers.{index}."
    with _open(folder) as f:
        names = {key[len(prefix):] for key in f.keys() if key.startswith(prefix)}
        assert names == set(layer.state_dict()), (index, names.symmetric_difference(layer.state_dict()))
        state = {name: f.get_tensor(prefix + name).to(dtype=torch.float32, copy=True)
                 for name in layer.state_dict()}
    layer.load_state_dict(state, strict=True, assign=True)
    return layer.eval().requires_grad_(False)


@torch.no_grad()
def apply_layer(layer, config, x):
    """Apply the causal HF block to independent windows, resetting positions to zero."""
    assert not layer.training and x.dtype == torch.float32 and x.device.type == "cpu"
    assert config._attn_implementation == "sdpa"
    positions = torch.arange(x.shape[1])
    rotary = Qwen3_5TextRotaryEmbedding(config, device=x.device)
    out = torch.empty_like(x)
    for i in range(0, x.shape[0], 2):
        # Text has identical position coordinates along all MRoPE dimensions.
        tile = x[i:i+2]
        pos_ids = positions.view(1, -1).expand(len(tile), -1)
        rot = rotary(tile, pos_ids.unsqueeze(0).expand(3, -1, -1))
        # No padding or cache. SDPA sets is_causal and DeltaNet resets every window.
        out[i:i+2] = layer(
            tile, attention_mask=None, position_ids=pos_ids, use_cache=False,
            past_key_values=None, position_embeddings=rot,
        )
    return out


@torch.no_grad()
def finish(folder: Path, config, x, ids):
    """Return top-1 token IDs and per-target NLL without materializing the whole head."""
    assert x.dtype == torch.float32 and x.shape[:2] == ids[:, 1:].shape
    shape = x.shape[:2]
    y = ids[:, 1:].reshape(-1)
    n = y.numel()
    with _open(folder) as f:
        norm = Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        norm.weight.copy_(f.get_tensor("model.language_model.norm.weight"))
        flat = x.reshape(n, config.hidden_size)
        h = torch.empty_like(flat)
        for i in range(0, n, _TOKEN_CHUNK):
            h[i:i+_TOKEN_CHUNK] = norm(flat[i:i+_TOKEN_CHUNK])
        assert int(y.min()) >= 0 and int(y.max()) < config.vocab_size
        top = torch.full((n,), -torch.inf, dtype=torch.float32)
        pred = torch.zeros(n, dtype=torch.long)
        log_z = torch.full_like(top, -torch.inf)
        true = torch.full_like(top, torch.nan)
        # Each vocabulary tile is converted to FP32 only once per evaluation.
        for start in range(0, config.vocab_size, _VOCAB_CHUNK):
            # Release resident mmap pages between vocabulary tiles.
            with _open(folder) as chunk:
                w = _tied_table(chunk, config)[start:start+_VOCAB_CHUNK].to(dtype=torch.float32, copy=True)
            for i in range(0, n, _TOKEN_CHUNK):
                s = slice(i, i + _TOKEN_CHUNK)
                logits = torch.nn.functional.linear(h[s], w)
                value, token = logits.max(dim=1)
                pred[s] = torch.where(value > top[s], token + start, pred[s])
                top[s] = torch.maximum(top[s], value)
                t = y[s] - start
                row = torch.where((t >= 0) & (t < len(w)))[0]
                true[i + row] = logits[row, t[row]]
                # Stable per-tile log partition, then a stable sum across tiles.
                logits.sub_(value[:, None]).exp_()
                log_z[s] = torch.logaddexp(log_z[s], value + logits.sum(1).log_())
                del logits
            del w
    nll = log_z - true
    assert torch.isfinite(nll).all()
    return pred.view(shape).numpy(), nll.view(shape).numpy()
