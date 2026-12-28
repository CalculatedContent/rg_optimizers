"""Validate the 400M layout while sharing the original local Open-Sci forward pass."""
from opensci import _OpenSci, projections
import json
from pathlib import Path
from types import SimpleNamespace
import torch
from safetensors.torch import load_file


def load(folder):
    folder = Path(folder)
    cfg = json.loads((folder / 'config.json').read_text())
    expected = dict(model_type='opensci', hidden_size=1024, head_dim=64, num_attention_heads=16,
                    num_key_value_heads=16, num_hidden_layers=22, intermediate_size=3840,
                    vocab_size=50304, max_position_embeddings=4096, mlp_bias=True, attention_bias=True,
                    qk_layernorm=True, hidden_act='silu', rms_norm_eps=1e-5, rope_theta=10000,
                    rope_scaling=None, tie_word_embeddings=True)
    mismatch = {k: cfg.get(k) for k, v in expected.items() if cfg.get(k) != v}
    if mismatch:
        raise ValueError(f'Unexpected Open-Sci v0.01 0.4B config fields {mismatch}')
    with torch.device('meta'):
        model = _OpenSci(SimpleNamespace(**cfg))
    state = load_file(str(folder / 'model.safetensors'), device='cpu')
    if 'lm_head.weight' in state and not torch.equal(state.pop('lm_head.weight'), state['model.embed_tokens.weight']):
        raise ValueError('Open-Sci output embedding differs from the declared tied embedding')
    if any(not x.is_floating_point() for x in state.values()):
        raise ValueError('Expected unquantized floating-point model weights')
    model.load_state_dict(state, strict=True, assign=True)
    return model.float().eval().requires_grad_(False)
