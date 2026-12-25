"""Data-only CPU scoring of the two Lanni-ni seed44 BabyLM ladders.

Reference: Lanni-ni/forgetting-transformer@9849a9fb449d4bb278b2d3ff601c59d05435d935
  eval_blimp_fast.py, load_model: load without updating the ALiBi epoch
  src/forgetting_transformer/model/dynamic_alibi/modeling_dynamic_alibi.py
  SHA-256 3c6548b500d8f23a33a42f0409de0ce32f629dca0ddbf6295751eb831284c085
The training-time counter is not saved. Evaluate the released model with
initial bias scale 1, as in the author's evaluation path.
"""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import torch
from torch.nn import functional as F
from safetensors.torch import load_file
from tokenizers import Tokenizer


def digest(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Text:
    def __init__(self, p):
        self.t = Tokenizer.from_file(str(p))
        if self.t.get_vocab_size(False) != 50254 or self.t.get_vocab_size(True) != 50277:
            raise ValueError("Unexpected Dynamic ALiBi tokenizer")

    def encode(self, text, add_special_tokens=False):
        return self.t.encode(text, add_special_tokens=add_special_tokens).ids


class Decoder(torch.nn.Module):
    def __init__(self, weights, depth, heads, d):
        super().__init__()
        self.config = SimpleNamespace(num_hidden_layers=depth, num_attention_heads=heads,
                                      hidden_size=d, vocab_size=50277)
        m = {256:768, 384:1024}[d]
        shapes = {'model.embeddings': (50277,d), 'model.norm': (d,), 'lm_head': (50277,d)}
        for i in range(depth):
            prefix = f'model.layers.{i}.'
            shapes.update({prefix + 'attn.' + p + '_proj': (d,d) for p in 'qkvo'})
            shapes.update({prefix + 'attn_norm': (d,), prefix + 'mlp_norm': (d,),
                           prefix + 'mlp.gate_proj': (2*m,d), prefix + 'mlp.down_proj': (d,m)})
        if set(weights) != {n+'.weight' for n in shapes}:
            raise ValueError("Unexpected Dynamic ALiBi parameter set")
        self.w = {}
        for name, shape in shapes.items():
            w = weights[name+'.weight']
            if tuple(w.shape) != shape or w.dtype != torch.float32:
                raise ValueError("Invalid " + name)
            self.w[name] = w
        # _get_slopes negates recursively for non-power-of-two head counts.
        # For H=6, the appended values are double-negated in the reference.
        slopes = [-1/4, -1/16, -1/64, -1/256] + ([1/2,1/8] if heads == 6 else [])
        self.slopes = torch.tensor(slopes, dtype=torch.float32)[None,:,None,None]

    def forward(self, input_ids, use_cache=False):
        if use_cache:
            raise ValueError("Only full, unpadded windows are supported")
        b, t = input_ids.shape
        h, d = self.config.num_attention_heads, self.config.hidden_size
        w = self.w
        def norm(x, name):
            return F.rms_norm(x, (d,), w[name], eps=1e-6)
        pos = torch.arange(t)
        future = pos[:,None] < pos[None,:]
        bias = self.slopes * pos
        x = F.embedding(input_ids, w['model.embeddings'])
        for i in range(self.config.num_hidden_layers):
            p = f'model.layers.{i}.'
            y = norm(x, p+'attn_norm')
            q,k,v = (F.linear(y,w[p+'attn.'+role+'_proj']).view(b,t,h,64).transpose(1,2)
                     for role in 'qkv')
            scores = (q @ k.transpose(-2,-1))/8.0 + bias
            att = scores.masked_fill(future, float('-inf')).softmax(-1) @ v
            x = x + F.linear(att.transpose(1,2).reshape(b,t,d),w[p+'attn.o_proj'])
            y = norm(x, p+'mlp_norm')
            gate, up = F.linear(y,w[p+'mlp.gate_proj']).chunk(2,-1)
            x = x + F.linear(F.silu(gate)*up,w[p+'mlp.down_proj'])
        return SimpleNamespace(logits=F.linear(norm(x,'model.norm'),w['lm_head']))


def projections(model):
    for i in range(model.config.num_hidden_layers):
        p = f'model.layers.{i}.'
        for role in 'QKVO':
            yield i, role, model.w[p+'attn.'+role.lower()+'_proj']
        gate, up = model.w[p+'mlp.gate_proj'].chunk(2,0)
        yield i, 'gate', gate
        yield i, 'up', up
        yield i, 'down', model.w[p+'mlp.down_proj']


def load(r, dl):
    allowed = {'dynamic_alibi_2_4_256_babylm_10m_seed44':(2,4,256),
               'dynamic_alibi_4_6_384_babylm_10m_seed44':(4,6,384)}
    n,h,d = allowed[r['model']]
    if (r['repo'] != f"Lanni-ni/{r['model']}_epoch{r['step']}" or
            not 1 <= int(r['step']) <= 10 or r.get('bos') or int(r['context']) != 256):
        raise ValueError("Unrecognized Dynamic ALiBi plan")
    cfg, tokens = Path(dl('config.json')), Path(dl('tokenizer.json'))
    c = json.loads(cfg.read_text())
    expected = dict(model_type='dynamic_alibi', hidden_size=d, num_hidden_layers=n, num_heads=h,
                    attention_bias=False, use_rope=False, use_alibi=True, use_dynamic_alibi=True,
                    hidden_act='swish', hidden_ratio=4, tie_word_embeddings=False, norm_eps=1e-6,
                    alibi_initial_slope=1.0, alibi_decay_rate=0.6, alibi_num_epochs=10)
    if (any(c.get(k)!=v for k,v in expected.items()) or c.get('num_kv_heads') not in [None,h]
            or c.get('window_size') is not None or c.get('intermediate_size') is not None
            or c.get('vocab_size') not in (50254,50277)):
        raise ValueError("Dynamic ALiBi configuration mismatch")
    r.update(architecture='dynamic_alibi', tokenizer_sha256=digest(tokens),
             config_sha256=digest(cfg), tok_source=r['repo']+'@'+r['sha'],
             config_vocab_size=c['vocab_size'], effective_vocab_size=50277,
             evaluation_metadata='Publisher evaluation default ALiBi epoch 0, scale 1. Full head including 23 added tokens.')
    if r['tokenizer_sha256'] != '870f4e2baa6b683221fa52004d5d6f40ab8c9d31961617304b78c910c2c3caf2':
        raise ValueError("Dynamic ALiBi tokenizer changed")
    tok = Text(tokens)
    weights = Path(dl('model.safetensors'))
    r['weights_sha256'] = digest(weights)
    if r['weights_sha256'] != r['expected_lfs']:
        raise ValueError("Dynamic ALiBi weights mismatch")
    return Decoder(load_file(str(weights), device='cpu'), n,h,d).eval(), tok, projections
