"""FP32 packed inference using the original nanoGPT block implementation."""
import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import common
from matrix import PATH,ROLES


class Projection(nn.Module):
    def __init__(self,storage,key):
        super().__init__()
        self.dense = key+'.dense' in storage
        for n in (['dense'] if self.dense else ['rows','coef','order']):
            a = storage[key+'.'+n]
            self.register_buffer('v_'+n,torch.from_numpy(a.astype(np.int64) if n=='order' else a))

    def forward(self,x):
        if self.dense:
            return F.linear(x,self.v_dense)
        y = F.linear(x,self.v_rows)
        return torch.cat((y,F.linear(y,self.v_coef)),dim=-1).index_select(-1,self.v_order)


class QKV(nn.Module):
    def __init__(self,storage,prefix):
        super().__init__()
        self.maps = nn.ModuleList([Projection(storage,prefix+k) for k in ('Q','K','V')])

    def forward(self,x):
        return torch.cat([f(x) for f in self.maps],dim=-1)


def restore(storage):
    """Build a working network from the compact archive alone."""
    net = common.GPT(common.GPTConfig(**common.ARCHITECTURE))
    # Unmodified fused projections remain a single operation.
    for b,block in enumerate(net.transformer.h):
        p = f'{b}.'
        if all(p+r+'.dense' in storage for r in ('Q','K','V')):
            block.attn.c_attn.weight.data.copy_(torch.from_numpy(
                np.concatenate([storage[p+r+'.dense'] for r in ('Q','K','V')])))
        else:
            block.attn.c_attn = QKV(storage,p)
        for r in ('O','FC1','FC2'):
            branch,field = PATH[r].split('.')
            setattr(getattr(block,branch),field,Projection(storage,p+r))
    for name,param in net.named_parameters():
        if name.endswith('attn.c_attn.weight'):
            continue
        param.data.copy_(torch.from_numpy(storage[name]))
    return net.eval()


class Runner:
    """Cache dense prefixes only before the earliest changed transformer block."""
    def __init__(self,net,tokens):
        self.y = tokens[1:].astype(np.int64)
        self.chunks = []
        self.dense_pred = None
        # Keep the training recipe's 64-token context and score every target once.
        cutoff = len(self.y)//64*64
        for start in range(0,cutoff,64*32):
            ids = tokens[start:min(start+64*32,cutoff)].astype(np.int64).reshape(-1,64)
            self.prefix(net,torch.from_numpy(ids))
        if cutoff<len(self.y):
            self.prefix(net,torch.tensor(tokens[cutoff:-1].astype(np.int64))[None,:])
        self.base, self.dense_pred, self.base_losses = self.run(net,4)

    def prefix(self,net,ids):
        x = net.transformer.wte(ids) + net.transformer.wpe(torch.arange(ids.size(1)))
        hs = [x]
        for block in net.transformer.h:
            hs.append(block(hs[-1]))
        self.chunks.append(hs)

    def run(self,net,first=0):
        all_logits = []
        for hs in self.chunks:
            x = hs[first]
            for i in range(first,4):
                x = net.transformer.h[i](x)
            all_logits.append(net.lm_head(net.transformer.ln_f(x)).reshape(-1,65))
        logits = torch.cat(all_logits)
        loss = F.cross_entropy(logits,torch.from_numpy(self.y),reduction='none').numpy()
        pred = logits.argmax(1).numpy().astype(np.uint8)
        nll = float(loss.mean(dtype=np.float64))
        assert np.isfinite(nll) and len(pred)==len(self.y)
        ok = int((pred==self.y).sum())
        changed = int((pred!=self.dense_pred).sum()) if self.dense_pred is not None else 0
        stats = dict(correct=ok,targets=len(pred),nll=nll,ppl=math.exp(nll),
                     accuracy_pct=100*ok/len(pred),changed=changed)
        return stats,pred,loss
