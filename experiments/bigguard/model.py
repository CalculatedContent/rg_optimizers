"""A small decoder with seven projections per block and a tied character head."""
import math
import torch
from torch import nn
from torch.nn import functional as F

D,H,KV,WIDTH,L,T,V=384,12,3,1280,16,64,65
DIM=D//H
CONFIG=dict(dim=D,heads=H,kv_heads=KV,mlp=WIDTH,layers=L,context=T,vocab=V)
ROLES=('Q','K','V','O','gate','up','down')

def rotate(x,cos,sin):
    a,b=x.chunk(2,dim=-1)
    return torch.cat((a*cos-b*sin,b*cos+a*sin),dim=-1)

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn_norm=nn.RMSNorm(D,eps=1e-5)
        self.ff_norm=nn.RMSNorm(D,eps=1e-5)
        self.Q=nn.Linear(D,D,False)
        self.K=nn.Linear(D,KV*DIM,False)
        self.V=nn.Linear(D,KV*DIM,False)
        self.O=nn.Linear(D,D,False)
        self.gate=nn.Linear(D,WIDTH,False)
        self.up=nn.Linear(D,WIDTH,False)
        self.down=nn.Linear(WIDTH,D,False)

    def forward(self,x,cos,sin):
        b,t,_=x.shape
        h=self.attn_norm(x)
        q=rotate(self.Q(h).view(b,t,H,DIM).transpose(1,2),cos,sin)
        k=rotate(self.K(h).view(b,t,KV,DIM).transpose(1,2),cos,sin)
        v=self.V(h).view(b,t,KV,DIM).transpose(1,2)
        a=F.scaled_dot_product_attention(q,k.repeat_interleave(H//KV,dim=1),
                                         v.repeat_interleave(H//KV,dim=1),is_causal=True)
        x=x+self.O(a.transpose(1,2).contiguous().view(b,t,D))
        h=self.ff_norm(x)
        return x+self.down(F.silu(self.gate(h))*self.up(h))

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed=nn.Embedding(V,D)
        self.blocks=nn.ModuleList([Block() for _ in range(L)])
        self.final=nn.RMSNorm(D,eps=1e-5)
        phase=torch.outer(torch.arange(T).float(),10000.**(-torch.arange(0,DIM,2).float()/DIM))
        self.register_buffer('cos',phase.cos(),persistent=False)
        self.register_buffer('sin',phase.sin(),persistent=False)
        for n,p in self.named_parameters():
            if p.dim()>1:
                sd=.02/math.sqrt(2*L) if n.endswith(('.O.weight','.down.weight')) else .02
                nn.init.normal_(p,std=sd)
        assert sum(p.numel() for p in self.parameters())==29528832
    def forward(self,tokens):
        t=tokens.size(1)
        assert 0<t<=T
        h=self.embed(tokens)
        for block in self.blocks:
            h=block(h,self.cos[:t],self.sin[:t])
        return F.linear(self.final(h),self.embed.weight)
