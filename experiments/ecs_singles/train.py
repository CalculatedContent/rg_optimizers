"""Train three linear layers with ReLU, momentum and cosine annealing."""
import gzip
import hashlib
import sys
import urllib.request
from pathlib import Path

import numpy as np
from scipy.special import log_softmax

BASE = 'https://storage.googleapis.com/tensorflow/tf-keras-datasets/'
HASH = {
    'mnist.npz': '731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1',
    'train-images-idx3-ubyte.gz': '3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84',
    'train-labels-idx1-ubyte.gz': 'a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845',
    't10k-images-idx3-ubyte.gz': '346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073',
    't10k-labels-idx1-ubyte.gz': '67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5',
}


def download(name):
    path = Path('data') / name
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        with urllib.request.urlopen(BASE + name, timeout=120) as f:
            path.write_bytes(f.read())
    if hashlib.sha256(path.read_bytes()).hexdigest() != HASH[name]:
        raise ValueError(name)
    return path


def data(dataset, test=False):
    n = 10000 if test else 60000
    if dataset == 'mnist':
        split = 'test' if test else 'train'
        with np.load(download('mnist.npz')) as obj:
            x, y = obj['x_' + split], obj['y_' + split]
    else:
        assert dataset == 'fashion'
        prefix = 't10k-' if test else 'train-'
        def read(name, offset):
            with gzip.open(download(prefix + name + '.gz')) as f:
                return np.frombuffer(f.read(), np.uint8, offset=offset)
        x = read('images-idx3-ubyte', 16)
        y = read('labels-idx1-ubyte', 8)
    x = x.reshape(n, 784).astype('f') / 255
    assert y.shape == (n,) and y.max() == 9
    if test:
        return x, y
    ids = np.random.default_rng(413).permutation(n)
    return [(x[i], y[i]) for i in np.split(ids, [50000, 55000])]


def forward(p, x):
    a, b, c, d, e, f = p
    h = np.maximum(x @ a.T + b, 0)
    j = np.maximum(h @ c.T + d, 0)
    return h, j, j @ e.T + f


def backward(p, x, y):
    h, j, logits = forward(p, x)
    v = np.exp(log_softmax(logits, axis=1))
    v[np.arange(len(y)), y] -= 1
    v /= len(y)
    u = (v @ p[4]) * (j > 0)
    t = (u @ p[2]) * (h > 0)
    return [t.T @ x, t.sum(0), u.T @ h, u.sum(0), v.T @ j, v.sum(0)]


def train(dataset, seed, epochs=25):
    (x, y), _, _ = data(dataset)
    rng = np.random.default_rng(seed)
    p = []
    for m, n in [(256, 784), (256, 256), (10, 256)]:
        p.extend([rng.normal(0, (2/n)**.5, (m, n)).astype('f'), np.zeros(m, 'f')])
    vel = [np.zeros_like(w) for w in p]
    for epoch in range(epochs):
        lr = .02 * (1 + np.cos(np.pi * epoch / epochs))
        idx = rng.permutation(len(x))
        for start in range(0, len(x), 256):
            batch = idx[start:start+256]
            for w, v, g in zip(p, vel, backward(p, x[batch], y[batch])):
                v *= .9
                v += g
                w -= lr * v
        if epoch % 5 == 4:
            print(dataset, seed, epoch + 1, 'train sample accuracy',
                  np.mean(forward(p, x[:2000])[2].argmax(1) == y[:2000]), flush=True)
    out = Path('out') / f'{dataset}-{seed}'
    out.mkdir(exist_ok=True, parents=True)
    np.savez(out / 'weights.npz', *p)


if __name__ == '__main__':
    train(sys.argv[1], int(sys.argv[2]))
