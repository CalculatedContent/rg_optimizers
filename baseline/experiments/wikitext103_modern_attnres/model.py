"""Small decoder with full depth-wise Attention Residuals (arXiv:2603.15031).
All weights random-init; pseudo-queries zero-init. No pretrained model weights.
"""
from types import SimpleNamespace
import torch
from torch import nn
from torch.nn import functional as F

def rms(x):
    return (x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)).to(x.dtype)

def site_name(depth):
    return f"block_{depth // 2}." + ("mlp" if depth % 2 else "attn")


class DepthMix(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.query = nn.Parameter(torch.zeros(d))
        self.key_scale = nn.Parameter(torch.ones(d))
    def forward(self, sources, route_collector=None, destination=None):
        v = torch.stack(sources, dim=0)
        k = rms(v).float() * self.key_scale.float()
        scores = (k * self.query.float()).sum(-1)
        a = scores.softmax(dim=0).to(v.dtype)
        if route_collector is not None:
            names = ["embedding"] + [site_name(i) for i in range(len(sources) - 1)]
            destination = destination or site_name(len(sources) - 1)
            route_collector.record("depth", destination, names, a.detach().movedim(0, -1))
        return (a.unsqueeze(-1)*v).sum(0)

class Attention(nn.Module):
    def __init__(self,c):
        super().__init__()
        d,h,g = c.hidden_size,c.num_attention_heads,c.num_key_value_heads
        self.h,self.g,self.hd = h,g,d//h
        assert h%g==0 and self.hd%2==0
        self.q = nn.Linear(d,d,bias=False)
        self.k = nn.Linear(d,g*self.hd,bias=False)
        self.v = nn.Linear(d,g*self.hd,bias=False)
        self.o = nn.Linear(d,d,bias=False)
        inv = 10000.0**(-torch.arange(0,self.hd,2,dtype=torch.float32)/self.hd)
        freqs = torch.arange(c.max_position_embeddings,dtype=torch.float32)[:,None]*inv[None,:]
        self.register_buffer("cos",freqs.cos(),persistent=False)
        self.register_buffer("sin",freqs.sin(),persistent=False)
    def rope(self,x):
        t=x.shape[-2]
        a,b=x[...,0::2],x[...,1::2]
        c,s=self.cos[:t].to(x.dtype),self.sin[:t].to(x.dtype)
        return torch.stack((a*c-b*s,a*s+b*c),dim=-1).flatten(-2)
    def forward(self,x,depth_history=None,route_collector=None,depth_index=None):
        b,t,d=x.shape
        q=self.q(x).reshape(b,t,self.h,self.hd).transpose(1,2)
        k=self.k(x).reshape(b,t,self.g,self.hd).transpose(1,2)
        v=self.v(x).reshape(b,t,self.g,self.hd).transpose(1,2)
        q,k=self.rope(rms(q)),self.rope(rms(k))
        if depth_history is not None:
            from depth_attention.mix import mix_values
            v, weights = mix_values(q, k, v, depth_history)
            depth_history.append((k, v))
            if route_collector is not None:
                names = [f"block_{i}.attn" for i in range(len(depth_history))]
                dest = f"block_{depth_index}.attn"
                route_collector.record("depth_kv", dest, names, weights.detach())
                for group in range(self.g):
                    route_collector.record("depth_kv_head", f"{dest}.kv{group}", names,
                                           weights[:, group].detach())
        k=k.repeat_interleave(self.h//self.g,dim=1)
        v=v.repeat_interleave(self.h//self.g,dim=1)
        z=F.scaled_dot_product_attention(q,k,v,is_causal=True)
        return self.o(z.transpose(1,2).reshape(b,t,d))

class MLP(nn.Module):
    def __init__(self,c):
        super().__init__()
        d,f=c.hidden_size,c.intermediate_size
        self.gate=nn.Linear(d,f,bias=False)
        self.up=nn.Linear(d,f,bias=False)
        self.down=nn.Linear(f,d,bias=False)
    def forward(self,x):
        return self.down(F.silu(self.gate(x))*self.up(x))

class Block(nn.Module):
    def __init__(self,c):
        super().__init__()
        d=c.hidden_size
        self.attn_mix=DepthMix(d)
        self.mlp_mix=DepthMix(d)
        self.attn_norm=nn.RMSNorm(d,eps=1e-6)
        self.mlp_norm=nn.RMSNorm(d,eps=1e-6)
        self.attention=Attention(c)
        self.mlp=MLP(c)
    def forward(self, sources, route_collector=None):
        sources.append(self.attention(self.attn_norm(self.attn_mix(sources, route_collector))))
        sources.append(self.mlp(self.mlp_norm(self.mlp_mix(sources, route_collector))))
        return sources

class Decoder(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.embed=nn.Embedding(c.vocab_size,c.hidden_size)
        self.layers=nn.ModuleList(Block(c) for _ in range(c.num_hidden_layers))
        self.final_mix=DepthMix(c.hidden_size)
        self.final_norm=nn.RMSNorm(c.hidden_size,eps=1e-6)
        for m in self.modules():
            if isinstance(m,(nn.Linear,nn.Embedding)):
                nn.init.normal_(m.weight,std=.02)
    def hidden_states(self, input_ids, route_collector=None):
        sources = [self.embed(input_ids)]
        for layer in self.layers:
            sources = layer(sources, route_collector)
        return self.final_norm(self.final_mix(sources, route_collector, "final"))

    def forward(self, input_ids, use_cache=False, route_collector=None):
        h = self.hidden_states(input_ids, route_collector)
        return SimpleNamespace(logits=F.linear(h,self.embed.weight))

def config():
    from transformers import GPTNeoXConfig
    return GPTNeoXConfig(vocab_size=50304,hidden_size=384,num_hidden_layers=6,
        num_attention_heads=6,num_key_value_heads=2,intermediate_size=1024,
        max_position_embeddings=1024,attention_dropout=0.,hidden_dropout=0.,
        tie_word_embeddings=True,hidden_act="silu",architecture_tag="modern_full_attnres_v1")

def smoke():
    c=config()
    model=Decoder(c)
    print("Parameters",sum(p.numel() for p in model.parameters()))
    x=torch.randint(c.vocab_size,(1,16))
    y=model(x).logits
    assert y.shape==(1,16,c.vocab_size) and y.isfinite().all()
    F.cross_entropy(y[:,:-1].flatten(0,1),x[:,1:].flatten()).backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    with torch.no_grad():
        other=x.clone(); other[:,8:]=torch.randint(c.vocab_size,(1,8))
        torch.testing.assert_close(model(x).logits[:,:8],model(other).logits[:,:8],rtol=1e-4,atol=1e-5)
    print("PASS: forward, backward, causal invariance")

if __name__=="__main__":
    smoke()
