"""Forward pass excerpted from the existing Tiny Shakespeare NumPy evaluator."""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from scipy.special import logsumexp, ndtr, softmax, entr

BASE = Path(__file__).resolve().parent
D, H, F, T = 128, 4, 32, 64
SEED = 97134
INPUT_SHA = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
VALID_SHA = "82bbf2bbaf78a5fe30d5a6fb03934bcc547f05ac5b80b9169fc2a657e7322a0f"
EXPECTED_LOSS = {"initial": 4.176442230452524, "final": 1.5164167557364803}


def validation_data(source):
    if source:
        raw = Path(source).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == INPUT_SHA
        text = raw.decode("utf-8")
        lookup = {c:i for i,c in enumerate(sorted(set(text)))}
        data = np.array([lookup[c] for c in text], dtype=np.uint8)
        data = data[int(.90*len(data)):int(.95*len(data))]
    else:
        data = np.load(BASE / "validation_ids.npy", allow_pickle=False)
    assert hashlib.sha256(data.tobytes()).hexdigest() == VALID_SHA
    return data


def load_model(path):
    with np.load(path, allow_pickle=False) as bundle:
        return {name.removeprefix("transformer.").removesuffix(".weight"):
                x.astype(np.float32) for name,x in bundle.items()}


def layer_norm(x, weight):
    y = x - x.mean(axis=-1, keepdims=True)
    return y * (1/np.sqrt((y*y).mean(axis=-1, keepdims=True) + 1e-5)) * weight


def heads(x):
    return x.reshape(*x.shape[:-1], H, F).transpose(0, 2, 1, 3)


def split(model, block=2):
    return np.split(model[f"h.{block}.attn.c_attn"], 3)


def run_block(x, model, block, probs=None):
    root = f"h.{block}."
    z = layer_norm(x, model[root + "ln_1"])
    if probs is None:
        q, k, v = map(heads, np.split(z @ model[root+"attn.c_attn"].T, 3, axis=-1))
        scores = (q @ k.swapaxes(-1,-2)) * x.dtype.type(F**-.5)
        probs = causal(scores)
    else:
        v = heads(z @ split(model, block)[2].T)
    update = (probs @ v).transpose(0,2,1,3).reshape(x.shape)
    x = x + update @ model[root + "attn.c_proj"].T
    y = layer_norm(x, model[root + "ln_2"]) @ model[root+"mlp.c_fc"].T
    return x + (y * ndtr(y)) @ model[root + "mlp.c_proj"].T


def causal(scores):
    i = np.arange(scores.shape[-1])
    return softmax(np.where(i[:,None] >= i, scores, -np.inf), axis=-1)


def batch_triples(data, count=32):
    # Original evaluation has 871 windows and one remaining 25-character prefix.
    for start in range(0,len(data)-1,T*count):
        n = min(count*T,len(data)-1-start)
        if n>=T:
            end=start+n//T*T
            yield data[start:end].reshape(-1,T), data[start+1:end+1].reshape(-1,T)
        if n%T:
            offset=start+n//T*T
            yield data[None,offset:offset+n%T], data[None,offset+1:offset+n%T+1]


