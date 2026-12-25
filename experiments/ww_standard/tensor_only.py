"""Preserve projection metrics if a custom forward pass cannot be trusted."""
from types import SimpleNamespace
from pathlib import Path
import re,hashlib,torch
from safetensors.torch import load_file


def project(w):
    pat=r'^(?:decoder_stack\.blocks|transformer|model\.layers|llama\.transformer\.h)\.(\d+)\.(.*)\.weight$'
    table={'attn.q_proj':'Q','attn.k_proj':'K','attn.v_proj':'V','attn.o_proj':'O',
           'self_attn.q_proj':'Q','self_attn.k_proj':'K','self_attn.v_proj':'V','self_attn.o_proj':'O',
           'attn.out_proj':'O','mlp.up_proj':'up','mlp.gate_proj':'gate','mlp.down_proj':'down',
           'mha.qkv.q_proj':'Q','mha.qkv.k_proj':'K','mha.qkv.v_proj':'V','mha.output_projection.o_proj':'O',
           'ffn.gate_proj':'gate','ffn.up_proj':'up','ffn.down_proj':'down','ffn.0':'up','ffn.2':'down',
           'attn.q_attn':'Q','attn.c_proj':'O'}
    for k,v in w.items():
        m=re.match(pat,k)
        if not m or v.ndim!=2:continue
        layer=int(m[1]);name=m[2]
        if name=='attn.kv_attn':
            # A fused KV layout is not assumed to be contiguous K then V.
            yield layer,'KV_fused',v
        elif name=='mlp.gate_proj' and k.replace('gate_proj','up_proj') not in w:
            yield layer,'gate_up_fused',v
        elif name in table:
            yield layer,table[name],v


def load(r,dl):
    path=r['raw'] or r['subdir']+'model.safetensors'
    p=Path(dl(path))
    with p.open('rb') as h:r['weights_sha256']=hashlib.file_digest(h,'sha256').hexdigest()
    if r.get('expected_lfs'):assert r['weights_sha256']==r['expected_lfs']
    if path.endswith('.pt') and r['family']=='FrankLM':
        w=torch.load(p,weights_only=True,map_location='cpu')['model_state_dict']
    else:
        assert path.endswith('.safetensors')
        w=load_file(str(p),device='cpu')
    pairs=list(project(w))
    if not pairs:raise ValueError("No recognized projections")
    model=torch.nn.Module()
    model.config=SimpleNamespace(num_hidden_layers=1+max(i for i,role,v in pairs))
    model.pairs=pairs
    r['architecture']=r['family']
    r['evaluation_error']='Projection-only data adapter, no validated forward pass or tokenizer'
    return model,None,lambda m:iter(m.pairs)
