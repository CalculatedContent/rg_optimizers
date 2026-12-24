"""Offline model construction for three raw checkpoint releases.

Only the config and tokenizer are read from the auxiliary Hub repositories.
No training code, pickle globals, or optimizer objects are executed.
"""
from pathlib import Path
import re

DOLMA = '294-288-pretrain-interaction/160M-exp'
SUBMARAT = 'submarat/gpt2-small-fineweb-edu-10b-checkpoints'
STEP = 'comfortxyz/lm70m-stepcredit-'

# Source config, tokenizer and exact revision for each family. StepCredit's
# DATASHEET.md and logs/settings.json specify NeoX 70M and Pythia tokenization.
PYTHIA_META = ('EleutherAI/pythia-70m', 'a39f36b100fe8a5377810d56c3f4789b9c53ac42',
               'config.json', 'tokenizer.json')
DOLMA_META = (DOLMA, 'effb3aef79b18759cd6caafc869e97a144937f19',
              'data-index-dose-sweep/config.json', 'tokenizer/tokenizer.json')
GPT2_META = ('submarat/gpt2-small-fineweb-edu-10b', 'ce74f376d11c266dedfa1d8b10d3f6b65b38a591',
             'config.json', 'tokenizer.json')


def _read(path, is_safe):
    import torch
    if is_safe:
        from safetensors.torch import load_file
        # The Dolma dose sweep's weights-conversion.json specifies that
        # each .safetensors file is exactly the original checkpoint['model'].
        d = load_file(str(path), device='cpu')
    else:
        d = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(d, dict):
        raise TypeError('Expected an ordinary dictionary of checkpoint parameters')
    for k in ('model', 'model_state_dict', 'state_dict'):
        if isinstance(d.get(k), dict):
            d = d[k]
            break
    if not d or not all(isinstance(k, str) and torch.is_tensor(t) for k, t in d.items()):
        raise TypeError('Malformed checkpoint state dict')
    for _ in range(4):
        prefix = next((p for p in ('module.', '_orig_mod.', 'model.') if all(k.startswith(p) for k in d)), None)
        if prefix is None:
            break
        d = {k[len(prefix):]: v for k,v in d.items()}
    return dict(d)


def _gpt2(state, cfg):
    """Map submarat/gpt2-small-repro, branch submarat/optim, gpt2_small/model.py."""
    import torch
    h, n = cfg.n_embd, cfg.n_head
    d = h // n
    e = state.pop('embed.W_E')
    u = state.pop('unembed.W_U', e)
    if u.shape != e.shape or not torch.equal(e, u):
        raise ValueError('Expected the FineWeb release to tie input and output embeddings')
    output_bias=state.pop('unembed.b_U',None)
    dest = {'transformer.wte.weight': e, 'lm_head.weight': e,
            'transformer.wpe.weight': state.pop('pos_embed.W_pos'),
            'transformer.ln_f.weight': state.pop('ln_final.w'),
            'transformer.ln_f.bias': state.pop('ln_final.b')}
    if output_bias is not None:
        if output_bias.shape!=(cfg.vocab_size,):raise ValueError('Unexpected vocabulary bias shape')
        dest['lm_head.bias']=output_bias
    for i in range(cfg.n_layer):
        a, b = f'blocks.{i}.', f'transformer.h.{i}.'
        for number in (1, 2):
            dest[b+f'ln_{number}.weight'] = state.pop(a+f'ln{number}.w')
            dest[b+f'ln_{number}.bias'] = state.pop(a+f'ln{number}.b')
        # Native GPT-2 Conv1D keeps its input dimension first. Stack all
        # heads for Q before K and V (unlike GPT-NeoX's head-major order).
        weights, biases = [], []
        for r in 'QKV':
            w = state.pop(a+'attn.W_'+r)
            bias = state.pop(a+'attn.b_'+r)
            if tuple(w.shape) != (n, h, d) or tuple(bias.shape) != (n,d):
                raise ValueError(f'Unexpected {r} layout at block {i}')
            weights.append(w.permute(1,0,2).reshape(h,h))
            biases.append(bias.flatten())
        dest[b+'attn.c_attn.weight'] = torch.cat(weights,dim=1)
        dest[b+'attn.c_attn.bias'] = torch.cat(biases)
        out = state.pop(a+'attn.W_O')
        if tuple(out.shape) != (n, d, h):
            raise ValueError(f'Unexpected output layout at block {i}')
        dest[b+'attn.c_proj.weight'] = out.reshape(h,h)
        dest[b+'attn.c_proj.bias'] = state.pop(a+'attn.b_O')
        # The source registers a static causal masking constant in each block.
        if a+'attn.IGNORE' in state and state.pop(a+'attn.IGNORE').item() != -float('inf'):
            raise ValueError('Unexpected causal mask constant')
        for src, tgt in [('in', 'c_fc'), ('out','c_proj')]:
            dest[b+'mlp.'+tgt+'.weight'] = state.pop(a+'mlp.W_'+src)
            dest[b+'mlp.'+tgt+'.bias'] = state.pop(a+'mlp.b_'+src)
    if state:
        raise ValueError(f'Unmapped GPT-2 keys: {list(state)[:5]}')
    return dest


def load(repo, local_path_for_single_torch_file, folder):
    """Return the native HF decoder and its pinned fast tokenizer."""
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import (GPT2Config, GPT2LMHeadModel, GPTNeoXConfig,
                              GPTNeoXForCausalLM, PreTrainedTokenizerFast)
    from transformers.modeling_utils import no_init_weights
    if repo == SUBMARAT:
        meta, cls, config_cls = GPT2_META, GPT2LMHeadModel, GPT2Config
    elif repo == DOLMA:
        meta, cls, config_cls = DOLMA_META, GPTNeoXForCausalLM, GPTNeoXConfig
    elif re.fullmatch(re.escape(STEP)+r's[012](?:-base|-wu1000?|-lr5e-4)?',repo):
        meta, cls, config_cls = PYTHIA_META, GPTNeoXForCausalLM, GPTNeoXConfig
    else:
        raise ValueError(f'Unknown supplementary model {repo}')
    owner, revision, config_path, tokenizer_path = meta
    def get(path):
        return hf_hub_download(owner, path, revision=revision, local_dir=Path(folder)/'aux')
    cfg = config_cls.from_json_file(get(config_path))
    cfg.use_cache = False
    cfg._attn_implementation = 'sdpa'
    tok = PreTrainedTokenizerFast(tokenizer_file=str(get(tokenizer_path)))
    path = Path(local_path_for_single_torch_file)
    # Accept renamed local files. Torch's zip and legacy formats start
    # with PK or a pickle protocol marker. The current Dolma release is safe.
    with path.open('rb') as f:
        header = f.read(4)
    safetensors = path.suffix == '.safetensors' or (
        repo == DOLMA and not header.startswith((b'PK', b'\x80')))
    state = _read(path, safetensors)
    if repo == SUBMARAT:
        if cfg.activation_function != 'gelu' or not cfg.tie_word_embeddings:
            raise ValueError('Wrong GPT-2 conversion configuration')
        if 'embed.W_E' in state:
            state = _gpt2(state,cfg)
    else:
        h = 768 if repo == DOLMA else 512
        if (cfg.hidden_size, cfg.num_hidden_layers, cfg.num_attention_heads, cfg.vocab_size) != (
                h, 12 if repo == DOLMA else 6, h//64, 50304):
            raise ValueError('Unexpected NeoX configuration')
    with no_init_weights():
        model = cls(cfg)
    if repo==SUBMARAT and 'lm_head.bias' in state:
        import torch
        # The original forward adds b_U after unembedding. Keep it for every token.
        model.lm_head.bias=torch.nn.Parameter(torch.empty_like(state['lm_head.bias']),requires_grad=False)
    expected = set(model.state_dict())
    # Transformers 5 calls NeoX's output projection lm_head. In 4.57.3
    # it is embed_out. Never overwrite, transpose or recreate the tensor.
    if cls is GPTNeoXForCausalLM and (set(state)-expected=={'lm_head.weight'}
            and expected-set(state)=={'embed_out.weight'}):
        state['embed_out.weight']=state.pop('lm_head.weight')
    if set(state) != expected:
        raise ValueError(f'Parameter mismatch, unexpected {sorted(set(state)-expected)[:5]}, '
                         f'missing {sorted(expected-set(state))[:5]}')
    model.load_state_dict(state, strict=True)
    model.tie_weights()
    if len(tok) > cfg.vocab_size:
        raise ValueError('Tokenizer exceeds the model vocabulary')
    return model.to(dtype=torch.float32).eval(), tok
