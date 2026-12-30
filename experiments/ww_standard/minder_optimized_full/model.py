"""Local, uncached CPU FP32 implementation of the published optimized Nanochat.
Reference: jkminder/d12_optimized_286m_seed1 modeling_nanochat_gpt.py,
publisher commit 563252e (MIT, derived from karpathy/nanochat).
No executable model files are downloaded; all parameters must load strictly.
"""
import json
from pathlib import Path
from types import SimpleNamespace
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

def norm(x):
    return F.rms_norm(x,(x.size(-1),))

class Block(nn.Module):
    def __init__(self,c,i):
        super().__init__()
        d=c.hidden_size
        self.c=c
        self.self_attn=nn.Module()
        for name in ("q_proj","k_proj","v_proj","o_proj"):
            setattr(self.self_attn,name,nn.Linear(d,d,bias=False))
        if i in c.value_embedding_layers:
            self.self_attn.ve_gate=nn.Linear(c.ve_gate_channels,c.num_key_value_heads,bias=False)
        self.mlp=nn.Module()
        self.mlp.up_proj=nn.Linear(d,c.intermediate_size,bias=False)
        self.mlp.down_proj=nn.Linear(c.intermediate_size,d,bias=False)

    def forward(self,x,ve,cos,sin):
        c=self.c
        b,t,d=x.shape
        shape=(b,t,c.num_attention_heads,d//c.num_attention_heads)
        u=norm(x)
        a=self.self_attn
        def qk(proj):
            p,q=proj(u).reshape(shape).chunk(2,dim=-1)
            return (norm(torch.cat((p*cos+q*sin,q*cos-p*sin),dim=-1))*c.qk_sharpen_scale).transpose(1,2)
        v=a.v_proj(u).reshape(shape)
        if ve is not None:
            gate=3*torch.sigmoid(a.ve_gate(u[...,:c.ve_gate_channels]))
            v=v+gate.unsqueeze(-1)*ve.reshape(shape)
        # Both short (512) and long (2048) windows encompass our 256-token
        # uncached input. Reject longer inputs rather than emulate incorrectly.
        assert t<=256
        y=F.scaled_dot_product_attention(qk(a.q_proj),qk(a.k_proj),v.transpose(1,2),is_causal=True)
        x=x+a.o_proj(y.transpose(1,2).contiguous().reshape(b,t,d))
        return x+self.mlp.down_proj(F.relu(self.mlp.up_proj(norm(x))).square())

class Nanochat(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.config=c
        d=c.hidden_size; n=c.num_hidden_layers
        self.model=nn.Module()
        self.model.embed_tokens=nn.Embedding(c.vocab_size,d)
        self.model.layers=nn.ModuleList(Block(c,i) for i in range(n))
        self.model.resid_lambdas=nn.Parameter(torch.empty(n))
        self.model.x0_lambdas=nn.Parameter(torch.empty(n))
        self.model.smear_gate=nn.Linear(c.smear_gate_channels,1,bias=False)
        self.model.smear_lambda=nn.Parameter(torch.empty(1))
        self.model.backout_lambda=nn.Parameter(torch.empty(1))
        self.model.value_embeds=nn.ModuleDict({str(i):nn.Embedding(c.vocab_size,d) for i in c.value_embedding_layers})
        self.lm_head=nn.Linear(d,c.vocab_size,bias=False)

    def forward(self,input_ids,use_cache=False):
        c=self.config; m=self.model
        assert not use_cache and 1<input_ids.size(1)<=256
        x=norm(m.embed_tokens(input_ids))
        gate=m.smear_lambda*torch.sigmoid(m.smear_gate(x[:,1:,:c.smear_gate_channels]))
        x=torch.cat((x[:,:1],x[:,1:]+gate*x[:,:-1]),dim=1)
        x0=x
        d=c.hidden_size//c.num_attention_heads
        idx=torch.arange(0,d,2,dtype=torch.float32,device=x.device)
        pos=torch.arange(x.size(1),dtype=torch.float32,device=x.device)
        angle=torch.outer(pos,1./c.rope_theta**(idx/d))[None,:,None,:]
        cos,sin=angle.cos(),angle.sin()
        backout=None
        for i,l in enumerate(m.layers):
            x=m.resid_lambdas[i]*x+m.x0_lambdas[i]*x0
            ve=m.value_embeds[str(i)](input_ids) if str(i) in m.value_embeds else None
            x=l(x,ve,cos,sin)
            if i==c.backout_layer: backout=x
        assert backout is not None
        x=x-m.backout_lambda*backout
        logits=self.lm_head(norm(x)).float()
        return SimpleNamespace(logits=c.logit_softcap*torch.tanh(logits/c.logit_softcap))

def projections(model):
    for i,l in enumerate(model.model.layers):
        for name in ("q","k","v","o"):
            yield i,name.upper(),getattr(l.self_attn,name+"_proj").weight.detach()
        for name in ("up","down"):
            yield i,name,getattr(l.mlp,name+"_proj").weight.detach()

def load(folder,depth,nominal):
    from transformers import PreTrainedTokenizerFast
    folder=Path(folder)
    raw=json.loads((folder/"config.json").read_text())
    d=depth*64
    expected=dict(model_type="nanochat_gpt",hidden_size=d,intermediate_size=4*d,
        num_attention_heads=depth//2,num_key_value_heads=depth//2,num_hidden_layers=depth,
        vocab_size=32768,bos_token_id=32759,max_position_embeddings=2048,
        logit_softcap=15.,rope_theta=100000.,window_pattern="SSSL",sliding_window=513,
        tie_word_embeddings=False,value_embedding_layers=list(range(1,depth,2)),
        use_smear=True,use_resid_lambdas=True,use_x0_lambdas=True,qk_sharpen_scale=1.2,
        backout_layer=depth//2,smear_gate_channels=24,ve_gate_channels=12)
    for k,v in expected.items():
        if raw.get(k)!=v: raise ValueError(f"Unsupported optimized Nanochat configuration {k}={raw.get(k)!r}; expected {v!r}")
    if "layer_types" in raw:
        assert raw["layer_types"]==["full_attention" if i%4==3 or i==depth-1 else "sliding_attention" for i in range(depth)]
    tok=PreTrainedTokenizerFast(tokenizer_file=str(folder/"tokenizer.json"),bos_token="<|bos|>",eos_token="<|bos|>")
    assert tok.bos_token_id==32759 and len(tok)==32768
    with torch.device("meta"):
        m=Nanochat(SimpleNamespace(**raw))
    state=load_file(str(folder/"model.safetensors"))
    m.load_state_dict(state,strict=True,assign=True)
    del state
    assert sum(p.numel() for p in m.parameters())=={286:286261730,537:536871738,897:896533746}[nominal]
    m.float().eval()
    return m,tok
