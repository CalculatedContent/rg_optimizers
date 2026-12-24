"""CPU inference for the original NeelNanda/GELU_1L512W_C4_Code weights.

Static architecture from cfg.json at bddc0e332f0ae84279e6a6a45d91b314899e1603.
Uses the raw Neel state layout described by TransformerLens v2.15.0
loading_from_pretrained.py (convert_neel_model_config and get_pretrained_state_dict).
No LayerNorm folding, weight centering, refactoring, or model-repo code.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

REPO = 'NeelNanda/GELU_1L512W_C4_Code'
TOKENIZER = 'NeelNanda/gpt-neox-tokenizer-digits'
TOKEN_REV = '0f6671571a20be9756b9991d978047c03b75e749'
D, H, DH, M, V, CTX = 512, 8, 64, 2048, 48262, 1024


class _Config(SimpleNamespace):
    def to_json_string(self):
        return json.dumps(vars(self), sort_keys=True)


class _Gelu(nn.Module):
    def __init__(self, state):
        super().__init__()
        self.config = _Config(model_type='neelnanda_gelu', n_layers=1, d_model=D,
                              n_heads=H, d_head=DH, d_mlp=M, n_ctx=CTX, d_vocab=V,
                              ln_eps=1e-5, act_fn='gelu', normalization='LN',
                              tokenizer_name=TOKENIZER, tokenizer_revision=TOKEN_REV)
        if not isinstance(state, dict):
            raise ValueError('Expected a raw TransformerLens state dictionary')
        seen = set()

        def take(key, *shape):
            w = state.get(key)
            if not isinstance(w, torch.Tensor) or tuple(w.shape) != shape or not w.is_floating_point():
                raise ValueError(f'Expected floating {key} {shape}, got {getattr(w, "shape", None)}')
            seen.add(key)
            return w.detach().float()

        add = self.register_buffer
        add('embedding', take('embed.W_E', V, D))
        add('position', take('pos_embed.W_pos', CTX, D))
        for name, prefix in [('ln1', 'blocks.0.ln1'), ('ln2', 'blocks.0.ln2'),
                             ('lnf', 'ln_final')]:
            add(name + '_w', take(prefix + '.w', D))
            add(name + '_b', take(prefix + '.b', D))

        # Standard linear weight orientation [out, in]. Concatenate heads in order.
        a = 'blocks.0.attn.'
        for name in 'QKV':
            raw = take(a + 'W_' + name, H, D, DH)
            add(name, raw.permute(0, 2, 1).reshape(D, D))
            add(name + '_b', take(a + 'b_' + name, H, DH).reshape(D))
        add('O', take(a + 'W_O', H, DH, D).reshape(D, D).T)
        add('O_b', take(a + 'b_O', D))
        m = 'blocks.0.mlp.'
        add('up', take(m + 'W_in', D, M).T)
        add('up_b', take(m + 'b_in', M))
        add('down', take(m + 'W_out', M, D).T)
        add('down_b', take(m + 'b_out', D))
        add('unembed', take('unembed.W_U', D, V).T)
        add('unembed_b', take('unembed.b_U', V) if 'unembed.b_U' in state else torch.zeros(V))
        # These are derived causal attention buffers in TransformerLens.
        extra = set(state) - seen - {a + 'mask', a + 'IGNORE'}
        if extra:
            raise ValueError(f'Unexpected weight keys: {sorted(extra)[:10]}')

    def forward(self, input_ids, use_cache=False):
        batch, length = input_ids.shape
        if use_cache or length > CTX:
            raise ValueError('Only uncached context lengths up to 1024 supported')
        x = F.embedding(input_ids, self.embedding) + self.position[:length]
        y = F.layer_norm(x, (D,), self.ln1_w, self.ln1_b, self.config.ln_eps)

        def project(w, b):
            return F.linear(y, w, b).view(batch, length, H, DH).transpose(1, 2)
        z = F.scaled_dot_product_attention(project(self.Q, self.Q_b), project(self.K, self.K_b),
                                           project(self.V, self.V_b), is_causal=True)
        x = x + F.linear(z.transpose(1, 2).reshape(batch, length, D), self.O, self.O_b)
        y = F.layer_norm(x, (D,), self.ln2_w, self.ln2_b, self.config.ln_eps)
        x = x + F.linear(F.gelu(F.linear(y, self.up, self.up_b)), self.down, self.down_b)
        x = F.layer_norm(x, (D,), self.lnf_w, self.lnf_b, self.config.ln_eps)
        return SimpleNamespace(logits=F.linear(x, self.unembed, self.unembed_b))


def load(repo, path, folder):
    from huggingface_hub import hf_hub_download
    from transformers import PreTrainedTokenizerFast

    if repo != REPO:
        raise ValueError(f'Unsupported repo {repo}')
    model = _Gelu(torch.load(path, map_location='cpu', weights_only=True)).eval()
    filename = hf_hub_download(repo_id=TOKENIZER, filename='tokenizer.json',
                               revision=TOKEN_REV, local_dir=Path(folder) / 'gelu_tok')
    tok = PreTrainedTokenizerFast(tokenizer_file=str(filename), bos_token='<|BOS|>',
                                  eos_token='<|EOS|>', pad_token='<|PAD|>')
    if (len(tok), tok.bos_token_id, tok.eos_token_id, tok.pad_token_id) != (V, 1, 0, 2):
        raise ValueError('Unexpected tokenizer vocabulary or special IDs')
    return model, tok


def projections(model):
    for role in ('K', 'Q', 'V', 'O', 'up', 'down'):
        yield 0, role, getattr(model, role).detach()
