"""OpenELM CoreNet base checkpoints, evaluated locally without remote model code.

Reference implementations and training configs:
https://github.com/apple/corenet/blob/main/projects/openelm/README-pretraining.md
https://github.com/apple/corenet/blob/main/corenet/modeling/models/language_modeling/general_gpt.py
https://github.com/apple/corenet/tree/main/projects/openelm/pretraining_configs
https://huggingface.co/apple/OpenELM-270M
"""
import hashlib
from pathlib import Path
from types import SimpleNamespace
import time
import unicodedata
import zipfile

ROLES = ['K', 'Q', 'V', 'O', 'up', 'gate', 'down']
STEPS = (50000, 100000, 150000, 200000, 250000, 300000, 330000, 335000, 340000, 345000, 350000)
SIZES = {'OpenELM-270M': (16, 1280), 'OpenELM-450M': (20, 1536), 'OpenELM-1.1B': (28, 2048), 'OpenELM-3B': (36, 3072)}
BASE = 'https://docs-assets.developer.apple.com/ml-research/models/corenet/v0.1.0/openelm/pretrained/'
LLAMA_TOKENIZER = '9e556afd44213b6bd1be2b850ebbbd98f5481437a8021afaf58ee7fb1818d347'


def rows(name):
    if name not in SIZES:
        raise ValueError(name)
    prefix = BASE + name.split('-')[1] + '/checkpoint_epoch_0_iter_'
    return [dict(model=name, repo='apple/' + name, revision=f'{prefix}{s - 1}.pt',
                 main=f'{prefix}{STEPS[-1] - 1}.pt', step=s) for s in STEPS]


def _download(url, target, row):
    import requests
    for attempt in range(4):
        try:
            with requests.get(url, stream=True, timeout=(20, 240)) as response:
                response.raise_for_status()
                for key, header in [('etag','ETag'),('modified','Last-Modified')]:
                    if row.get(key) and response.headers.get(header) != row[key]:
                        raise ValueError(f'Publisher {header} changed')
                if response.status_code != 200 or not response.url.startswith('https://'):
                    raise IOError('Incomplete or insecure checkpoint response')
                sha = hashlib.sha256()
                with target.open('wb') as f:
                    for chunk in response.iter_content(4 * 1024**2):
                        sha.update(chunk)
                        f.write(chunk)
                length = int(response.headers.get('Content-Length', 0))
                if (length and target.stat().st_size != length) or target.stat().st_size < 480_000_000:
                    raise IOError(f'Unexpected checkpoint size {target.stat().st_size} for {url}')
                return sha.hexdigest()
        except (requests.RequestException, OSError):
            target.unlink(missing_ok=True)
            if attempt == 3:
                raise
            time.sleep(2 ** (attempt + 1))


def _tokenizer(folder):
    from huggingface_hub import hf_hub_download
    from transformers import LlamaTokenizer

    # Same Llama-2 SentencePiece model used by Apple. The checkpoint output
    # embedding includes additional padding rows and has 32,128 entries.
    path = hf_hub_download(repo_id='hf-internal-testing/llama-tokenizer',
                           filename='tokenizer.model', cache_dir=str(folder / 'tok'))
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != LLAMA_TOKENIZER:
        raise ValueError('Unexpected Llama tokenizer digest')

    class Tokenizer(LlamaTokenizer):
        def prepare_for_tokenization(self, text, **kwargs):
            return super().prepare_for_tokenization(unicodedata.normalize('NFC', text), **kwargs)

    tok = Tokenizer(vocab_file=str(path), legacy=True, add_bos_token=True,
                    add_eos_token=False, model_max_length=2048)
    if (tok.vocab_size, tok.bos_token_id, tok.eos_token_id) != (32000, 1, 2):
        raise ValueError('Unexpected Llama tokenizer vocabulary')
    return tok


def _validate(state, size):
    depth, width = SIZES[size]
    head_dim = 128 if size == 'OpenELM-3B' else 64
    shapes = {'token_embeddings.weight': (32128, width), 'norm.weight': (width,)}
    for i in range(depth):
        base = f'layers.{i}.'
        q_size = state[base + 'attn.out_proj.weight'].shape[1]
        hidden = state[base + 'ffn.proj_2.weight'].shape[1]
        if q_size < 4 * head_dim or q_size % (4 * head_dim) or hidden % 256:
            raise ValueError(f'Bad OpenELM projection layout in layer {i}')
        shapes.update({base + k + '.weight': v for k, v in {
            'attn_norm': (width,), 'ffn_norm': (width,),
            'attn.qkv_proj': (q_size + q_size // 2, width),
            'attn.q_norm': (head_dim,), 'attn.k_norm': (head_dim,),
            'attn.out_proj': (width, q_size),
            'ffn.proj_1': (2 * hidden, width), 'ffn.proj_2': (width, hidden),
        }.items()})
    if set(state) != set(shapes):
        raise ValueError(f'Unexpected or missing OpenELM keys {sorted(set(state) ^ set(shapes))[:8]}')
    for k, expected in shapes.items():
        if tuple(state[k].shape) != expected or not state[k].is_floating_point():
            raise ValueError(f'Expected {k} {expected}, got {state[k].shape} {state[k].dtype}')


def _model(state, size):
    import torch
    from torch import nn
    from torch.nn import functional as F
    depth, width = SIZES[size]
    head_dim = 128 if size == 'OpenELM-3B' else 64
    _validate(state, size)

    def rms(x, w):
        return (x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1e-6)) * w.float()

    class OpenELM(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(num_hidden_layers=depth, hidden_size=width, vocab_size=32128, model_type='openelm')
            # Preserve CoreNet parameter names without allocating an empty model.
            self.layers = nn.ModuleList(nn.Module() for _ in range(depth))
            for k, v in state.items():
                current = self
                for component in k.split('.')[:-1]:
                    if not hasattr(current, component):
                        current.add_module(component, nn.Module())
                    current = getattr(current, component)
                current.register_parameter('weight', nn.Parameter(v, requires_grad=False))

        def forward(self, input_ids, use_cache=False):
            if use_cache:
                raise ValueError('The probe uses complete sequences only')
            batch, length = input_ids.shape
            if not 0 < length <= 2048:
                raise ValueError('Context outside the training range')
            table = self.token_embeddings.weight.float()
            x = F.embedding(input_ids, table)
            inv = 1.0 / 10000 ** (torch.arange(0, head_dim, 2, device=x.device, dtype=x.dtype) / head_dim)
            phase = torch.outer(torch.arange(length, device=x.device, dtype=x.dtype), inv).repeat(1, 2)
            cos, sin = phase.cos(), phase.sin()

            def rotate(y):
                left, right = y.chunk(2, dim=-1)
                return y * cos + torch.cat((-right, left), dim=-1) * sin

            for layer in self.layers:
                attn = layer.attn
                qkv = F.linear(rms(x, layer.attn_norm.weight), attn.qkv_proj.weight.float())
                kv_heads = qkv.shape[-1] // (6 * head_dim)
                q, k, v = qkv.view(batch, length, -1, head_dim).transpose(1, 2).split(
                    (4 * kv_heads, kv_heads, kv_heads), dim=1)
                q = rotate(rms(q, attn.q_norm.weight))
                k = rotate(rms(k, attn.k_norm.weight))
                z = F.scaled_dot_product_attention(q, k.repeat_interleave(4, dim=1),
                                                    v.repeat_interleave(4, dim=1), is_causal=True)
                x = x + F.linear(z.transpose(1, 2).reshape(batch, length, -1), attn.out_proj.weight.float())
                ff = F.linear(rms(x, layer.ffn_norm.weight), layer.ffn.proj_1.weight.float())
                gate, up = ff.chunk(2, dim=-1)
                x = x + F.linear(F.silu(gate) * up, layer.ffn.proj_2.weight.float())
            return SimpleNamespace(logits=F.linear(rms(x, self.norm.weight), table))

    return OpenELM().eval()


def load(row, folder):
    import torch
    size = row['model']
    url = row['revision']
    if url not in {r['revision'] for r in rows(size)} | {BASE + size.split('-')[1] + '/checkpoint_average.pt'}:
        raise ValueError('Apple checkpoint URL does not match this model and step')
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    tok = _tokenizer(folder)
    path = folder / url.rsplit('/', 1)[1]
    digest = _download(url, path, row)
    if row.get('source_bytes') and path.stat().st_size != row['source_bytes']:
        raise ValueError('Publisher file size changed')
    print('CORENET', size, row['step'], 'SHA256', digest, 'TOKENIZER', LLAMA_TOKENIZER, flush=True)
    if row.get('weights_sha256') and row['weights_sha256'] != digest:
        raise ValueError('Apple checkpoint content changed')
    state = torch.load(path, map_location='cpu', weights_only=True, mmap=zipfile.is_zipfile(path))
    if not isinstance(state, dict):
        raise ValueError('Expected a CoreNet state dict')
    for field in ('model', 'model_state_dict', 'state_dict'):
        if field in state and isinstance(state[field], dict):
            state = state[field]
            break
    print('CORENET_KEYS', list(state)[:12], flush=True)
    for prefix in ('module.', '_orig_mod.', 'model.', 'transformer.'):
        if state and all(k.startswith(prefix) for k in state):
            state = {k[len(prefix):]: v for k, v in state.items()}
    state = {k.replace('_checkpoint_wrapped_module.', '').replace('_fsdp_wrapped_module.', ''): v
             for k, v in state.items()}
    model = _model(state, size)
    model.weights_sha256 = digest
    model.tokenizer_sha256 = LLAMA_TOKENIZER
    row['weights_sha256'] = digest
    return model, tok


def projections(model):
    for i, layer in enumerate(model.layers):
        out = layer.attn.out_proj.weight
        d = out.shape[1]
        query, key, value = layer.attn.qkv_proj.weight.split((d, d // 4, d // 4), dim=0)
        gate, up = layer.ffn.proj_1.weight.chunk(2, dim=0)
        for role, weight in zip(ROLES, (key, query, value, out, up, gate, layer.ffn.proj_2.weight)):
            yield i, role, weight.detach()
