"""Independent CPU inference from a compact Shakespeare NPZ with NumPy and SciPy."""
from pathlib import Path
import sys

import numpy as np
from scipy.special import ndtr, softmax, log_softmax


def normalize(x,gain):
    u = x - x.mean(axis=-1,keepdims=True)
    return u / np.sqrt(np.mean(u*u,axis=-1,keepdims=True)+1e-5) * gain


def project(w,key,x):
    if key+'.dense' in w:
        return x @ w[key+'.dense'].T
    h = x @ w[key+'.rows'].T
    return np.concatenate([h,h@w[key+'.coef'].T],axis=-1)[...,w[key+'.order']]


def logits(w,ids):
    """Input consists of a batch of sequences of up to 64 character IDs."""
    n,t = ids.shape
    assert 1<=t<=64
    tok = w['transformer.wte.weight']
    x = tok[ids]+w['transformer.wpe.weight'][:t]
    mask = np.triu(np.ones((t,t),dtype=bool),1)
    for i in range(4):
        p = str(i)+'.'
        root = 'transformer.h.'+p
        h = normalize(x,w[root+'ln_1.weight'])
        q,k,v = [project(w,p+r,h).reshape(n,t,4,32).swapaxes(1,2) for r in 'QKV']
        scores = (q @ k.swapaxes(-1,-2)) * np.float32(32**-.5)
        scores[...,mask] = -np.inf
        vout = (softmax(scores,axis=-1) @ v).swapaxes(1,2).reshape(n,t,128)
        x = x + project(w,p+'O',vout)
        h = project(w,p+'FC1',normalize(x,w[root+'ln_2.weight']))
        x = x + project(w,p+'FC2',h*ndtr(h))
    return normalize(x,w['transformer.ln_f.weight']) @ tok.T


def score(w,ids):
    losses,preds = [],[]
    stops = list(range(0,len(ids)-1,64))
    for i in range(0,len(stops),32):
        starts = stops[i:i+32]
        if starts[-1]+64>len(ids)-1:
            starts=starts[:-1]
        if starts:
            seq = np.array([ids[j:j+64] for j in starts])
            preds.append(logits(w,seq).reshape(-1,65))
    if (len(ids)-1)%64:
        preds.append(logits(w,ids[None,stops[-1]:-1]).reshape(-1,65))
    out = np.vstack(preds)
    y = ids[1:]
    assert len(out)==len(y)
    nll = -log_softmax(out,axis=-1)[np.arange(len(y)),y].mean(dtype=float)
    return dict(targets=len(y),nll=float(nll),ppl=float(np.exp(nll)),
                correct=int(np.sum(out.argmax(1)==y)))


if __name__ == '__main__':
    # python inference.py checkpoint.npz input.txt validation
    import hashlib
    data = Path(sys.argv[2]).read_bytes()
    assert hashlib.sha256(data).hexdigest()=='86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed'
    text = data.decode()
    vocab = {v:i for i,v in enumerate(sorted(set(text)))}
    ids = np.array([vocab[c] for c in text])
    a,b = int(.90*len(ids)),int(.95*len(ids))
    with np.load(sys.argv[1],allow_pickle=False) as f:
        print(score(dict(f),{'validation':ids[a:b],'test':ids[b:]}[sys.argv[3]]))
