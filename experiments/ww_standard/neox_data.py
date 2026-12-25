"""Read native NeoX model weights only. Never unpickle the training state.

The fallback layout table is checked against publisher random-seed0 HF
configs at the revisions below. It permits projection measurements only.
A local native recipe matching the pinned publisher reference also permits
evaluation with the reference config and tokenizer. Otherwise skip scoring.
"""
import hashlib
import json
import pickletools
import re
import shutil
import tempfile
import zipfile
from types import SimpleNamespace

import torch

LAYOUT = {
    '14M': (128, 4, 6, 'ec0f094197f4824ccc7971befc6bf8ce6a74c0cd'),
    '31M': (256, 8, 6, '356ceb78edf98f0f3c4f4c23c1095d783e2092d7'),
    '70M': (512, 8, 6, 'c43b7e154145926c3a5c9bc39e3eb8eede5d6688'),
    '160M': (768, 12, 12, 'cb2fee49c8e37910c6faf480493bdea1e25cd57b'),
    '410M': (1024, 16, 24, '5b8816386b991a81934ddcfc452df4ba5cc18e79'),
    '1B': (2048, 8, 16, '9d189d2c9441bad98c54bca7fbff11fd92707b75'),
}


def digest(file):
    with open(file, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def state_only(path):
    # Only protocol-2 DeepSpeed files beginning with {'module': ...,
    # 'optimizer': ...}. Static opcode parsing never executes the payload.
    # Retain just the first entry and referenced tensor data. Reject unknown
    # globals. No custom unpicklers, allowlist extensions or remote code.
    with zipfile.ZipFile(path) as src, tempfile.TemporaryFile(dir=path.parent) as tmp:
        [(prefix,)] = [(n[:-8],) for n in src.namelist() if n.endswith('/data.pkl')]
        meta = src.getinfo(prefix + 'data.pkl')
        if meta.file_size > 32*1024**2:
            raise ValueError('Excessive checkpoint metadata')
        data = src.read(meta)
        if not data.startswith(b'\x80\x02}q\x00(X\x06\x00\x00\x00module'):
            raise ValueError('Unknown NeoX state header')
        storage = set()
        end = None
        for op, value, offset in pickletools.genops(data):
            if op.name == 'GLOBAL' and value not in {
                'collections OrderedDict', 'torch._utils _rebuild_tensor_v2',
                'torch HalfStorage', 'torch FloatStorage', 'torch BFloat16Storage',
            }:
                raise ValueError('Unsupported model state type ' + value)
            if op.name == 'BINUNICODE':
                if value == 'optimizer':
                    end = offset
                    break
                if re.fullmatch('[0-9]+', value):
                    storage.add(value)
        if not end or not storage or data[end-1:end] not in (b'u', b'b'):
            raise ValueError('Unrecognized NeoX module boundary')
        with zipfile.ZipFile(tmp, 'w', allowZip64=True) as dst:
            dst.writestr('weights/data.pkl', data[:end] + b'u.')
            for key in ('version', 'byteorder'):
                if prefix + key in src.namelist():
                    dst.writestr('weights/' + key, src.read(prefix + key))
            for key in sorted(storage):
                name = 'data/' + key
                info = src.getinfo(prefix + name)
                if info.compress_type != zipfile.ZIP_STORED or info.file_size > 6 * 1024**3:
                    raise ValueError('Unsupported storage')
                with src.open(info) as inp, dst.open('weights/' + name, 'w', force_zip64=True) as out:
                    shutil.copyfileobj(inp, out, 1024**2)
        tmp.seek(0)
        obj = torch.load(tmp, map_location='cpu', weights_only=True)
    if set(obj) != {'module'}:
        raise ValueError('Unexpected state fields')
    return obj['module']


def tensors(names, dl, r):
    parts = sorted((int(m[1]), f) for f in names
                   if (m := re.fullmatch(r'layer_([0-9]+)-model_00-model_states\.pt', f)))
    if parts:
        state, hashes = {}, []
        for ix, f in parts:
            p = dl(f)
            hashes.append(digest(p))
            local = torch.load(p, map_location='cpu', weights_only=True)
            state.update({f'sequential.{ix}.{k}': v for k, v in local.items()})
        r['weights_sha256'] = ','.join(hashes)
    else:
        p = dl('mp_rank_00_model_states.pt')
        r['weights_sha256'] = digest(p)
        state = state_only(p)
    if not state or any(not isinstance(v, torch.Tensor) or not v.is_floating_point()
                        for v in state.values()):
        raise ValueError('Expected floating-point NeoX tensors')
    return state


def block(weights, d, h):
    qkv = weights['attention.query_key_value.weight']
    if qkv.shape != (3*d, d):
        raise ValueError('Invalid packed projection')
    packed = qkv.reshape(h, 3, d//h, d)
    out = [(role, packed[:, i].reshape(d, d)) for i, role in enumerate('QKV')]
    for role, key, shape in [('O', 'attention.dense.weight', (d, d)),
                             ('up', 'mlp.dense_h_to_4h.weight', (4*d, d)),
                             ('down', 'mlp.dense_4h_to_h.weight', (d, 4*d))]:
        if weights[key].shape != shape:
            raise ValueError('Invalid ' + role + ' shape')
        out.append((role, weights[key]))
    return out


def projections(model):
    d, h = model.config.hidden_size, model.config.num_attention_heads
    for i in range(model.config.num_hidden_layers):
        prefix = f'sequential.{i + 2}.'
        for role, tensor in block({k[len(prefix):]: v for k,v in model.raw.items()
                                   if k.startswith(prefix)}, d, h):
            yield i, role, tensor


def hf_state(raw, n):
    names = {'sequential.0.word_embeddings.weight': 'gpt_neox.embed_in.weight',
             f'sequential.{n+4}.final_linear.weight': 'embed_out.weight'}
    for key in ('weight', 'bias'):
        names[f'sequential.{n+3}.norm.{key}'] = f'gpt_neox.final_layer_norm.{key}'
    result = {}
    for key, value in raw.items():
        if key in names:
            result[names[key]] = value
            continue
        m = re.fullmatch(r'sequential\.(\d+)\.(.+)', key)
        if not m or not 2 <= int(m[1]) < n + 2:
            raise ValueError('Unknown NeoX parameter ' + key)
        if m[2] != 'attention.rotary_emb.inv_freq':
            result[f'gpt_neox.layers.{int(m[1])-2}.{m[2]}'] = value
    return result


def load(r, base, dl, names):
    size = re.fullmatch(r'mohdelgaar/gpt-neox-([0-9]+[MB])-.+', r['repo'])[1]
    d, h, n, ref = LAYOUT[size]
    r['architecture'] = 'gpt_neox'
    r['layout_reference'] = f'mohdelgaar/gpt-neox-{size}-random_300B-seed0@{ref}'
    raw = tensors(names, dl, r)
    keys = {k for k in raw if k.endswith('.query_key_value.weight')}
    if len(keys) != n:
        raise ValueError('Inconsistent layer count')
    for k, v in raw.items():
        if k.endswith('.rotary_emb.inv_freq') and v.numel() != d//h//8:
            raise ValueError('Rotary dimensions disagree with expected head count')
    fallback = torch.nn.Module()
    fallback.config = SimpleNamespace(hidden_size=d, num_attention_heads=h, num_hidden_layers=n)
    fallback.raw = raw
    list(projections(fallback))
    try:
        from transformers import GPTNeoXConfig, GPTNeoXForCausalLM, PreTrainedTokenizerFast
        source, revision = r['repo'], r['sha']
        if not {'config.json', 'tokenizer.json'} <= set(names):
            # The publisher also provides native NeoX configs as JSON in yml files.
            # Use its pinned, same-size HF settings only on exact recipe agreement.
            yml = [x for x in names if x.startswith('configs/') and x.endswith(('.yml','.yaml'))]
            if len(yml)!=1:
                raise ValueError('No unique local architecture metadata')
            native_path=dl(yml[0])
            native=json.loads(native_path.read_text())
            required={'num-layers':n,'hidden-size':d,'num-attention-heads':h,
                      'pos-emb':'rotary','rotary-pct':0.25,'no-weight-tying':True,
                      'gpt-j-residual':True,'vocab-file':'pythia_pile/20B_tokenizer.json',
                      'tokenizer-type':'HFTokenizer','max-position-embeddings':2048}
            if not all(native.get(k)==v for k,v in required.items()):
                raise ValueError('Native config does not match reference')
            source=f'mohdelgaar/gpt-neox-{size}-random_300B-seed0'
            revision=ref
            r['native_config_sha256']=digest(native_path)
            r['evaluation_metadata']='pinned publisher seed0 tokenizer and matching architecture, checked against native config'
        cfg, tokfile = dl('config.json',source,revision), dl('tokenizer.json',source,revision)
        r['config_sha256'], r['tokenizer_sha256'] = digest(cfg), digest(tokfile)
        r['tok_source'] = source + '@' + revision
        config = GPTNeoXConfig.from_dict(json.loads(cfg.read_text()))
        if (config.hidden_size, config.num_attention_heads, config.num_hidden_layers) != (d,h,n):
            raise ValueError('Local model config disagrees with state layout')
        tok = PreTrainedTokenizerFast(tokenizer_file=str(tokfile))
        if source != r['repo'] and not (config.rotary_pct==0.25 and config.max_position_embeddings==2048
                and config.use_parallel_residual and not config.tie_word_embeddings):
            raise ValueError('Publisher reference has incompatible RoPE or residual settings')
        model = GPTNeoXForCausalLM(config)
        model.load_state_dict(hf_state(raw, n), strict=True)
        model.raw = raw
        return model.eval(), tok, projections
    except Exception as ex:
        r['evaluation_error'] = f'{type(ex).__name__}: {str(ex)[:300]}'
        return fallback, None, projections
