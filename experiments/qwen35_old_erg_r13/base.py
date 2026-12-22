"""Independent one-projection interventions for Qwen 3.5 with old ERG ranks."""
import csv,json,time,sys,gc,ctypes,os,math,hashlib
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open
import forward35 as fw

folder=Path(os.environ['QDIR'])
base=Path(os.environ['SCRATCH'])
cache=base/'projected'
work=base/'single'
work.mkdir(exist_ok=True,parents=True)
t0=time.time()
def log(*args):print(f'{time.time()-t0:.2f}',*args,flush=True)
rows=list(csv.DictReader(open('Qwen35_2B_old_ERG_ranks.csv')))
assert len(rows)==228 and len({(r['block'],r['matrix']) for r in rows})==228
conf=fw.Qwen3_5TextConfig(**json.loads((folder/'config.json').read_text())['text_config'])
conf._attn_implementation='sdpa'
conf.use_cache=False
def clean():
    gc.collect()
    ctypes.CDLL(None).malloc_trim(0)
def view(w,name):
    if name.startswith('linear_attn.in_proj_qkv.weight.'):
        return w.chunk(3,dim=0)['QKV'.index(name.split('.')[-1])]
    if name.startswith('self_attn.q_proj.weight.'):
        return w.view(8,2,256,2048)[:,['Q','gate'].index(name.split('.')[-1])]
    assert name.endswith('.weight'),name
    return w
def batch(layer,x):
    assert x.dim()==3
    l=x.shape[1]
    pos=torch.arange(l)[None,:].expand(len(x),-1)
    return layer(x,attention_mask=None,position_ids=pos,use_cache=False,past_key_values=None,
                 position_embeddings=rotary(x,pos.unsqueeze(0).expand(3,-1,-1)))
def apply_into(layer,x,dst,chunk):
    assert x.shape==dst.shape
    for i in range(0,len(x),chunk):
        dst[i:i+chunk].copy_(batch(layer,x[i:i+chunk]))
