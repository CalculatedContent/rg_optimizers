"""Data-only CPU inference for AKIO and Lab Tiny PT-BR base weights."""
import hashlib
import json
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from safetensors.torch import load_file


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


class Decoder(torch.nn.Module):
    def __init__(self, cfg, tensors, akio):
        super().__init__()
        self.akio = akio
        c = cfg['architecture'] if akio else cfg
        if akio and (cfg['model_type'] != 'akio' or c['tie_embeddings'] is not True):
            raise ValueError('Unsupported AKIO configuration')
        d, heads, depth, context = [int(c[k]) for k in (
            ('d_model','n_heads','n_layers','max_seq_len') if akio else
            ('n_embd','n_head','n_layer','block_size'))]
        vocab = int(c['vocab_size'])
        ff = int(c['d_ff']) if akio else 4*d
        if not (0 < heads <= d <= 1024 and d % (2*heads) == 0 and 0 < depth <= 64):
            raise ValueError('Unsupported attention dimensions')
        self.config = SimpleNamespace(model_type='akio' if akio else 'lab_tiny_ptbr',
            hidden_size=d, num_attention_heads=heads, num_hidden_layers=depth,
            max_position_embeddings=context, vocab_size=vocab, rope_theta=float(c['rope_theta']))
        self.eps = float(c['norm_eps']) if akio else 1e-6
        remaining = dict(tensors)

        def take(key, *shape):
            t = remaining.pop(key+'.weight')
            if t.shape != shape or not t.is_floating_point():
                raise ValueError(f'Invalid tensor for {key}: {t.shape} {t.dtype}')
            return t.float()

        self.embed = take('tok_emb' if akio else 'wte', vocab, d)
        self.final = take('norm_f' if akio else 'ln_f', d)
        self.layers = []
        for i in range(depth):
            prefix = f'blocks.{i}.'
            layer = {
                'norm1': take(prefix+('n1' if akio else 'ln1'), d),
                'norm2': take(prefix+('n2' if akio else 'ln2'), d),
                'qkv': take(prefix+'attn.qkv', 3*d, d),
                'O': take(prefix+('attn.out' if akio else 'attn.proj'), d, d),
                'up': take(prefix+('mlp.up' if akio else 'mlp.fc'), ff, d),
                'down': take(prefix+('mlp.down' if akio else 'mlp.proj'), d, ff)}
            if akio:
                layer['gate'] = take(prefix+'mlp.gate', ff, d)
            self.layers.append(layer)
        if 'lm_head.weight' in remaining and not torch.equal(take('lm_head', vocab, d), self.embed):
            raise ValueError('Untied head')
        if remaining:
            raise ValueError(f'Unexpected tensors: {list(remaining)[:3]}')

    def forward(self, input_ids, use_cache=False):
        c = self.config
        if use_cache or input_ids.size(1) > c.max_position_embeddings:
            raise ValueError('Unsupported context or KV cache')
        h = c.num_attention_heads
        width = c.hidden_size // h
        pos = torch.arange(input_ids.size(1), dtype=torch.float32)
        phase = torch.outer(pos, 1 / (c.rope_theta ** (torch.arange(0, width, 2).float() / width)))
        cs, sn = phase.cos(), phase.sin()

        def rotate(t):
            a, b = t.unflatten(-1, (-1, 2)).unbind(-1)
            return torch.stack([a*cs - b*sn, a*sn + b*cs], -1).flatten(-2)

        def normalize(x, scale):
            return F.rms_norm(x, (c.hidden_size,), scale, self.eps)

        x = F.embedding(input_ids, self.embed)
        for layer in self.layers:
            fused = F.linear(normalize(x, layer['norm1']), layer['qkv'])
            q, k, v = (t.unflatten(-1, (h, width)).transpose(1, 2) for t in fused.chunk(3, -1))
            result = F.scaled_dot_product_attention(rotate(q), rotate(k), v, is_causal=True)
            x = x + F.linear(result.transpose(1, 2).flatten(2), layer['O'])
            y = normalize(x, layer['norm2'])
            up = F.linear(y, layer['up'])
            act = F.silu(F.linear(y, layer['gate'])) * up if self.akio else F.gelu(up)
            x = x + F.linear(act, layer['down'])
        return SimpleNamespace(logits=F.linear(normalize(x, self.final), self.embed))


def projections(model):
    for i, layer in enumerate(model.layers):
        for role, matrix in zip(('Q', 'K', 'V'), layer['qkv'].chunk(3, 0)):
            yield i, role, matrix
        for role in ('O', 'up', 'gate', 'down'):
            if role in layer:
                yield i, role, layer[role]


def load(r, base, dl, names):
    akio = r['family'] == 'AKIO'
    if not akio and r['family'] != 'Lab Tiny PT-BR':
        raise ValueError('Unsupported compact family')
    cfg = dl('config.json')
    path = dl('model.safetensors' if akio else 'base/model.safetensors')
    r['config_sha256'], r['weights_sha256'] = digest(cfg), digest(path)
    if r.get('expected_lfs') and r['expected_lfs'] != r['weights_sha256']:
        raise ValueError('Weight digest differs from pinned file')
    model = Decoder(json.loads(cfg.read_text()), load_file(str(path), device='cpu'), akio)
    r['architecture'] = model.config.model_type
    r['rope_theta'] = model.config.rope_theta
    filename = 'akio_sp.model' if akio else 'tokenizer.json'
    if filename not in names:
        return model.eval(), None, projections
    tp = dl(filename)
    r['tokenizer_sha256'] = digest(tp)
    r['tok_source'] = r['repo']+'@'+r['sha']+':'+filename
    if akio:
        from sentencepiece import SentencePieceProcessor
        encoder = SentencePieceProcessor(model_file=str(tp))
        if encoder.vocab_size() != model.config.vocab_size:
            raise ValueError('Unexpected SentencePiece vocabulary')
    else:
        from tokenizers import Tokenizer
        encoder = Tokenizer.from_file(str(tp))
        encoder.no_truncation()
        encoder.no_padding()
        if encoder.get_vocab_size() != model.config.vocab_size:
            raise ValueError('Unexpected tokenizer vocabulary')

    class Tokens:
        def encode(self, text, add_special_tokens=False):
            if add_special_tokens:
                raise ValueError('Only raw encoding is supported')
            if akio:
                return encoder.encode(text, out_type=int)
            return encoder.encode(text, add_special_tokens=False).ids

    return model.eval(), Tokens(), projections
