"""Validate the 1.7B layout while sharing the original local Open-Sci forward pass."""
from opensci import _OpenSci, projections
import json
from pathlib import Path
from types import SimpleNamespace
import torch
from safetensors.torch import load_file


def load(folder):
    folder = Path(folder)
    cfg = json.loads((folder / 'config.json').read_text())
    expected = dict(model_type='opensci', hidden_size=2048, head_dim=64, num_attention_heads=32,
                    num_key_value_heads=32, num_hidden_layers=24, intermediate_size=8192,
                    vocab_size=50304, max_position_embeddings=4096, mlp_bias=True, attention_bias=True,
                    qk_layernorm=True, hidden_act='silu', rms_norm_eps=1e-5, rope_theta=10000,
                    rope_scaling=None, tie_word_embeddings=True)
    mismatch = {k: cfg.get(k) for k, v in expected.items() if cfg.get(k) != v}
    if mismatch:
        raise ValueError(f'Unexpected Open-Sci v0.01 1.7B config fields {mismatch}')
    with torch.device('meta'):
        model = _OpenSci(SimpleNamespace(**cfg))
    state = load_file(str(folder / 'model.safetensors'), device='cpu')
    if 'lm_head.weight' in state and not torch.equal(state.pop('lm_head.weight'), state['model.embed_tokens.weight']):
        raise ValueError('Open-Sci output embedding differs from the declared tied embedding')
    if any(x.dtype not in (torch.bfloat16, torch.float16, torch.float32) for x in state.values()):
        raise ValueError('Expected unquantized floating-point model weights')
    model.source_bf16 = all(x.dtype == torch.bfloat16 for x in state.values() if x.ndim == 2)
    model.load_state_dict(state, strict=True, assign=True)
    return model.float().eval().requires_grad_(False)
