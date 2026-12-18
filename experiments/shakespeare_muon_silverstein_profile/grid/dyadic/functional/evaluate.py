"""Tiny Shakespeare replay. Forward pass follows power_law_fit/verify_sgdm_numpy.py
at b3e4647d436833f7d47823ec9a26c8dc4db416d9. Evaluate all next characters or a fixed block panel."""
import numpy as np
from scipy.special import logsumexp,ndtr,softmax
def forward(state, ids):
    batch, length = ids.shape

    def norm(x, name):
        a = x - x.mean(axis=-1, keepdims=True)
        return a / np.sqrt((a*a).mean(axis=-1, keepdims=True) + 1e-5) * state[name+'.weight']

    x = state['transformer.wte.weight'][ids] + state['transformer.wpe.weight'][:length]
    mask = np.triu(np.ones((length, length), bool), 1)
    for i in range(4):
        def linear(x, name):
            return x @ state[root + name + '.weight'].T

        root = f'transformer.h.{i}.'
        z = linear(norm(x, root+'ln_1'), 'attn.c_attn')
        q, k, v = [a.reshape(batch, length, 4, 32).transpose(0, 2, 1, 3)
                   for a in np.split(z, 3, axis=-1)]
        scores = (q @ k.swapaxes(-1, -2)) * np.float32(32**(-.5))
        scores[:, :, mask] = -np.inf
        att = (softmax(scores, axis=-1) @ v).transpose(0, 2, 1, 3).reshape(batch, length, 128)
        x = x + linear(att, 'attn.c_proj')
        z = linear(norm(x, root+'ln_2'), 'mlp.c_fc')
        x = x + linear(z * ndtr(z), 'mlp.c_proj')
    return norm(x, 'transformer.ln_f') @ state['lm_head.weight'].T


def evaluate(state, tokens):
    count, nll, correct = len(tokens)-1, 0., 0
    for start in range(0, count, 12*64):
        length = min(count-start, 12*64)
        end = start + (length // 64)*64
        for a, b, width in [(start, end, 64), (end, start+length, length % 64)]:
            if not width:
                continue
            preds = forward(state, tokens[a:b].reshape(-1, width)).reshape(-1, 65)
            y = tokens[a+1:b+1]
            nll += (logsumexp(preds, axis=-1) - preds[np.arange(b-a), y]).sum(dtype=float)
            correct += np.count_nonzero(preds.argmax(axis=1) == y)
    return dict(nll=nll/count, correct=correct, targets=count, accuracy=correct/count)



def sampled(tokens,blocks,seed):
    """Sample distinct aligned 64-character windows without training-time overlap."""
    idx=np.random.default_rng(seed).choice((len(tokens)-1)//64,blocks,replace=False)
    windows=tokens[64*idx[:,None]+np.arange(65)]
    return windows[:,:64],windows[:,1:]

def panel(state,batch):
    x,y=batch
    preds=forward(state,x).reshape(-1,65)
    y=y.ravel()
    loss=logsumexp(preds,axis=-1)-preds[np.arange(len(y)),y]
    scores=preds.argmax(axis=-1)
    return dict(nll=loss.mean(dtype=float),correct=(scores==y).sum(),accuracy=(scores==y).mean(),targets=len(y))
